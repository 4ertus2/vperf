// GPU analog of simd_levels.cpp: same "weighted dot product" shape, but the
// hot loop runs as an OpenGL ES 3.1 compute shader on the GPU (AMD iGPU via
// EGL+GBM render node). No GL/EGL/GBM headers or link-time GPU libs needed -
// everything is dlopen'd, so it builds with just a C++ compiler and -ldl.
//
// Usage: gpu_dot <fixed-pass-count>
// A fixed pass count makes runs comparable, like simd_levels.

#include <dlfcn.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef unsigned int GLenum;
typedef unsigned int GLuint;
typedef int GLint;
typedef int GLsizei;
typedef char GLchar;
typedef void GLvoid;
typedef intptr_t GLsizeiptr;
typedef intptr_t GLintptr;

typedef void *EGLDisplay;
typedef void *EGLContext;
typedef void *EGLSurface;
typedef void *EGLConfig;
typedef void *EGLNativeDisplayType;
typedef int EGLint;
typedef unsigned int EGLBoolean;
#define EGL_NO_DISPLAY ((EGLDisplay)0)
#define EGL_NO_CONTEXT ((EGLContext)0)
#define EGL_NO_SURFACE ((EGLSurface)0)
#define EGL_NONE 0x3038
#define EGL_RENDERABLE_TYPE 0x3040
#define EGL_OPENGL_ES3_BIT 0x00000040
#define EGL_CONTEXT_MAJOR_VERSION 0x3098
#define EGL_CONTEXT_MINOR_VERSION 0x30FB
#define EGL_OPENGL_ES_API 0x30A0
#define EGL_PLATFORM_GBM_MESA 0x31D7

#define GL_COMPUTE_SHADER 0x91B9
#define GL_COMPILE_STATUS 0x8B81
#define GL_LINK_STATUS 0x8B82
#define GL_SHADER_STORAGE_BUFFER 0x90D2
#define GL_DYNAMIC_COPY 0x88EA

static void die(const char *msg) {
    fprintf(stderr, "gpu_dot: %s\n", msg);
    exit(1);
}
static void *sym(void *lib, const char *name) {
    void *p = dlsym(lib, name);
    if (!p) {
        fprintf(stderr, "gpu_dot: missing symbol %s\n", name);
        exit(2);
    }
    return p;
}

int main(int argc, char **argv) {
    int passes = argc > 1 ? atoi(argv[1]) : 2000;
    const unsigned N = 1024 * 256;
    const unsigned local = 256;

    void *gbm = dlopen("libgbm.so.1", RTLD_NOW | RTLD_GLOBAL);
    void *egl = dlopen("libEGL.so.1", RTLD_NOW | RTLD_GLOBAL);
    void *gl = dlopen("libGL.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!gbm || !egl || !gl) die("dlopen libgbm/libEGL/libGL failed (need Mesa userspace)");

    typedef void *(*p_gbm_create_device)(int);
    typedef void (*p_gbm_device_destroy)(void *);
    p_gbm_create_device gbm_create_device = (p_gbm_create_device)sym(gbm, "gbm_create_device");
    p_gbm_device_destroy gbm_device_destroy = (p_gbm_device_destroy)sym(gbm, "gbm_device_destroy");

    int fd = open("/dev/dri/renderD128", O_RDWR);
    if (fd < 0) fd = open("/dev/dri/card1", O_RDWR);
    if (fd < 0) die("cannot open /dev/dri/renderD128 (GPU render node)");
    void *gbm_dev = gbm_create_device(fd);
    if (!gbm_dev) die("gbm_create_device failed");

    typedef EGLDisplay (*p_eglGetPlatformDisplayEXT)(unsigned int, void *, const EGLint *);
    typedef EGLDisplay (*p_eglGetDisplay)(EGLNativeDisplayType);
    typedef EGLBoolean (*p_eglInitialize)(EGLDisplay, EGLint *, EGLint *);
    typedef EGLBoolean (*p_eglBindAPI)(unsigned int);
    typedef EGLBoolean (*p_eglChooseConfig)(EGLDisplay, const EGLint *, EGLConfig *, EGLint, EGLint *);
    typedef EGLContext (*p_eglCreateContext)(EGLDisplay, EGLConfig, EGLContext, const EGLint *);
    typedef EGLBoolean (*p_eglMakeCurrent)(EGLDisplay, EGLSurface, EGLSurface, EGLContext);
    typedef EGLBoolean (*p_eglTerminate)(EGLDisplay);
    typedef void *(*p_eglGetProcAddress)(const char *);

    p_eglGetProcAddress eglGetProcAddress = (p_eglGetProcAddress)sym(egl, "eglGetProcAddress");
    p_eglGetDisplay eglGetDisplay = (p_eglGetDisplay)dlsym(egl, "eglGetDisplay");
    p_eglGetPlatformDisplayEXT eglGetPlatformDisplayEXT =
        (p_eglGetPlatformDisplayEXT)dlsym(egl, "eglGetPlatformDisplayEXT");
    if (!eglGetPlatformDisplayEXT)
        eglGetPlatformDisplayEXT = (p_eglGetPlatformDisplayEXT)eglGetProcAddress("eglGetPlatformDisplayEXT");
    if (!eglGetPlatformDisplayEXT)
        eglGetPlatformDisplayEXT = (p_eglGetPlatformDisplayEXT)eglGetProcAddress("eglGetPlatformDisplay");

    p_eglInitialize eglInitialize = (p_eglInitialize)sym(egl, "eglInitialize");
    p_eglBindAPI eglBindAPI = (p_eglBindAPI)sym(egl, "eglBindAPI");
    p_eglChooseConfig eglChooseConfig = (p_eglChooseConfig)sym(egl, "eglChooseConfig");
    p_eglCreateContext eglCreateContext = (p_eglCreateContext)sym(egl, "eglCreateContext");
    p_eglMakeCurrent eglMakeCurrent = (p_eglMakeCurrent)sym(egl, "eglMakeCurrent");
    p_eglTerminate eglTerminate = (p_eglTerminate)sym(egl, "eglTerminate");

    EGLDisplay dpy = EGL_NO_DISPLAY;
    if (eglGetPlatformDisplayEXT)
        dpy = eglGetPlatformDisplayEXT((unsigned int)EGL_PLATFORM_GBM_MESA, gbm_dev, NULL);
    if (dpy == EGL_NO_DISPLAY && eglGetDisplay)
        dpy = eglGetDisplay((EGLNativeDisplayType)gbm_dev);
    if (dpy == EGL_NO_DISPLAY) die("no EGL display");
    EGLint major = 0, minor = 0;
    if (!eglInitialize(dpy, &major, &minor)) die("eglInitialize failed");
    fprintf(stderr, "gpu_dot: EGL %d.%d\n", (int)major, (int)minor);
    if (!eglBindAPI(EGL_OPENGL_ES_API)) die("eglBindAPI failed");

    EGLint cfg_attribs[] = {EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT, EGL_NONE};
    EGLConfig cfg;
    EGLint ncfg = 0;
    if (!eglChooseConfig(dpy, cfg_attribs, &cfg, 1, &ncfg) || ncfg < 1) {
        EGLint cfg2[] = {EGL_NONE};
        if (!eglChooseConfig(dpy, cfg2, &cfg, 1, &ncfg) || ncfg < 1) die("eglChooseConfig failed");
    }
    EGLint ctx_attribs[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 1, EGL_NONE};
    EGLContext ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctx_attribs);
    if (ctx == EGL_NO_CONTEXT) {
        EGLint ctx2[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 2, EGL_NONE};
        ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctx2);
    }
    if (ctx == EGL_NO_CONTEXT) die("eglCreateContext failed (need GLES 3.1 compute)");
    if (!eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx)) die("eglMakeCurrent failed");

#define GP(fn, ret, ...)                                                        \
    typedef ret (*p_##fn)(__VA_ARGS__);                                         \
    p_##fn fn = (p_##fn)eglGetProcAddress(#fn);                                 \
    if (!fn) fn = (p_##fn)dlsym(gl, #fn);                                       \
    if (!fn) {                                                                  \
        fprintf(stderr, "gpu_dot: missing GL symbol %s\n", #fn);               \
        return 3;                                                               \
    }
    GP(glCreateShader, GLuint, GLenum)
    GP(glShaderSource, void, GLuint, GLsizei, const GLchar *const *, const GLint *)
    GP(glCompileShader, void, GLuint)
    GP(glGetShaderiv, void, GLuint, GLenum, GLint *)
    GP(glGetShaderInfoLog, void, GLuint, GLsizei, GLsizei *, GLchar *)
    GP(glCreateProgram, GLuint, void)
    GP(glAttachShader, void, GLuint, GLuint)
    GP(glLinkProgram, void, GLuint)
    GP(glGetProgramiv, void, GLuint, GLenum, GLint *)
    GP(glGetProgramInfoLog, void, GLuint, GLsizei, GLsizei *, GLchar *)
    GP(glUseProgram, void, GLuint)
    GP(glGenBuffers, void, GLsizei, GLuint *)
    GP(glBindBuffer, void, GLenum, GLuint)
    GP(glBufferData, void, GLenum, GLsizeiptr, const void *, GLenum)
    GP(glBindBufferBase, void, GLenum, GLuint, GLuint)
    GP(glDispatchCompute, void, GLuint, GLuint, GLuint)
    GP(glFinish, void, void)
    GP(glGetError, GLenum, void)
    GP(glMapBufferRange, void *, GLenum, GLintptr, GLsizeiptr, unsigned int)
    GP(glUnmapBuffer, unsigned char, GLenum)
    GP(glGetUniformLocation, GLint, GLuint, const GLchar *)
    GP(glUniform1ui, void, GLint, GLuint)
#undef GP

    // Dot product: for each element compute sum_k (x[i]*w[i]) with a dependent
    // chain to keep GPU ALUs busy (GPU analog of simd_levels' fixed-pass kernel).
    const char *src =
        "#version 310 es\n"
        "layout(local_size_x=256) in;\n"
        "layout(std430, binding=0) buffer X { float x[]; };\n"
        "layout(std430, binding=1) buffer W { float w[]; };\n"
        "layout(std430, binding=2) buffer O { float o[]; };\n"
        "uniform uint iters;\n"
        "void main(){\n"
        "  uint i = gl_GlobalInvocationID.x;\n"
        "  float a = x[i];\n"
        "  float b = w[i];\n"
        "  float s = 0.0;\n"
        "  for(uint k=0u;k<iters;k++){\n"
        "    s = a*b + s;\n"
        "    a = s * 0.999999 + a * 0.000001;\n"
        "  }\n"
        "  o[i] = s;\n"
        "}\n";

    GLuint sh = glCreateShader(GL_COMPUTE_SHADER);
    glShaderSource(sh, 1, &src, NULL);
    glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[4096];
        glGetShaderInfoLog(sh, sizeof(log), NULL, log);
        fprintf(stderr, "gpu_dot: shader compile: %s\n", log);
        return 4;
    }
    GLuint prog = glCreateProgram();
    glAttachShader(prog, sh);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[4096];
        glGetProgramInfoLog(prog, sizeof(log), NULL, log);
        fprintf(stderr, "gpu_dot: link: %s\n", log);
        return 5;
    }
    glUseProgram(prog);

    float *hx = (float *)malloc(N * sizeof(float));
    float *hw = (float *)malloc(N * sizeof(float));
    for (unsigned i = 0; i < N; i++) {
        hx[i] = (float)(i % 1024) / 1024.0f;
        hw[i] = 1.000001f;
    }
    GLuint bufs[3];
    glGenBuffers(3, bufs);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[0]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)(N * sizeof(float)), hx, 0x88E4 /*STATIC_DRAW*/);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[1]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)(N * sizeof(float)), hw, 0x88E4);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[2]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)(N * sizeof(float)), NULL, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, bufs[0]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, bufs[1]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, bufs[2]);

    GLint loc = glGetUniformLocation(prog, "iters");
    glUniform1ui(loc, 4096u);

    /* warmup */
    glDispatchCompute(N / local, 1, 1);
    glFinish();
    GLenum err = glGetError();
    if (err) fprintf(stderr, "gpu_dot: gl error after warmup: 0x%x\n", (unsigned)err);

    struct timespec t0;
    struct timespec t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    double sink = 0.0;
    for (int p = 0; p < passes; p++) {
        glDispatchCompute(N / local, 1, 1);
        glFinish();
        if ((p % 50) == 0) {
            glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[2]);
            float *m = (float *)glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, 4096, 0x0001 /*READ*/);
            if (m) {
                sink += m[0] + m[1023];
                glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
            }
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double el = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
    printf("passes=%d N=%u sink=%.6f elapsed=%.3f\n", passes, N, sink, el);

    free(hx);
    free(hw);
    eglTerminate(dpy);
    gbm_device_destroy(gbm_dev);
    close(fd);
    return 0;
}
