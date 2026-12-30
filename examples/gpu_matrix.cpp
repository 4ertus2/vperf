// GPU analog of matrix.cpp: dense matrix multiplication on the GPU.
//
// Two kernels, selectable at runtime (same names as matrix.cpp):
//   naive  - one thread per output element, inner k loop over global memory
//   tiled  - 16x16 shared-memory tiles (classic blocked GPU matmul)
//
// Both use float (like matrix.cpp f32 kernels) and run as GLES 3.1 compute
// shaders via EGL+GBM. No GL/EGL/GBM headers or link-time GPU libs needed -
// everything is dlopen'd, so it builds with just a C++ compiler and -ldl.
//
// Usage: gpu_matrix [N [KERNEL [PASSES]]]
//   N      matrix size (default 2048; 2048x2048 float = 16 MiB per matrix)
//   KERNEL naive|tiled (default tiled)
//   PASSES dispatch count (default 10; repeats the multiply for a heavier run)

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
    fprintf(stderr, "gpu_matrix: %s\n", msg);
    exit(1);
}
static void *sym(void *lib, const char *name) {
    void *p = dlsym(lib, name);
    if (!p) {
        fprintf(stderr, "gpu_matrix: missing symbol %s\n", name);
        exit(2);
    }
    return p;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static GLuint build_program(const char *src,
                            GLuint (*glCreateShader)(GLenum),
                            void (*glShaderSource)(GLuint, GLsizei, const GLchar *const *, const GLint *),
                            void (*glCompileShader)(GLuint),
                            void (*glGetShaderiv)(GLuint, GLenum, GLint *),
                            void (*glGetShaderInfoLog)(GLuint, GLsizei, GLsizei *, GLchar *),
                            GLuint (*glCreateProgram)(void),
                            void (*glAttachShader)(GLuint, GLuint),
                            void (*glLinkProgram)(GLuint),
                            void (*glGetProgramiv)(GLuint, GLenum, GLint *),
                            void (*glGetProgramInfoLog)(GLuint, GLsizei, GLsizei *, GLchar *)) {
    GLuint sh = glCreateShader(GL_COMPUTE_SHADER);
    glShaderSource(sh, 1, &src, NULL);
    glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[4096];
        glGetShaderInfoLog(sh, sizeof(log), NULL, log);
        fprintf(stderr, "gpu_matrix: shader compile: %s\n", log);
        exit(4);
    }
    GLuint prog = glCreateProgram();
    glAttachShader(prog, sh);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[4096];
        glGetProgramInfoLog(prog, sizeof(log), NULL, log);
        fprintf(stderr, "gpu_matrix: link: %s\n", log);
        exit(5);
    }
    return prog;
}

int main(int argc, char **argv) {
    const unsigned N = argc > 1 ? (unsigned)atoi(argv[1]) : 2048u;
    const char *kernel = argc > 2 ? argv[2] : "tiled";
    const int passes = argc > 3 ? atoi(argv[3]) : 10;
    if (N == 0) die("N must be > 0");
    const int use_tiled = strcmp(kernel, "tiled") == 0;
    const int use_naive = strcmp(kernel, "naive") == 0;
    if (!use_tiled && !use_naive) die("kernel must be 'naive' or 'tiled'");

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
    fprintf(stderr, "gpu_matrix: EGL %d.%d\n", (int)major, (int)minor);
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
        fprintf(stderr, "gpu_matrix: missing GL symbol %s\n", #fn);            \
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

    const char *src_naive =
        "#version 310 es\n"
        "layout(local_size_x=16, local_size_y=16) in;\n"
        "layout(std430, binding=0) readonly buffer A { float a[]; };\n"
        "layout(std430, binding=1) readonly buffer B { float b[]; };\n"
        "layout(std430, binding=2) writeonly buffer C { float c[]; };\n"
        "uniform uint N;\n"
        "void main(){\n"
        "  uint row = gl_GlobalInvocationID.y;\n"
        "  uint col = gl_GlobalInvocationID.x;\n"
        "  if (row >= N || col >= N) return;\n"
        "  float sum = 0.0;\n"
        "  for (uint k = 0u; k < N; k++) {\n"
        "    sum += a[row * N + k] * b[k * N + col];\n"
        "  }\n"
        "  c[row * N + col] = sum;\n"
        "}\n";

    /* Tiled 16x16: same math, but A and B tiles live in shared memory. */
    const char *src_tiled =
        "#version 310 es\n"
        "layout(local_size_x=16, local_size_y=16) in;\n"
        "layout(std430, binding=0) readonly buffer A { float a[]; };\n"
        "layout(std430, binding=1) readonly buffer B { float b[]; };\n"
        "layout(std430, binding=2) writeonly buffer C { float c[]; };\n"
        "uniform uint N;\n"
        "shared float As[16][16];\n"
        "shared float Bs[16][16];\n"
        "void main(){\n"
        "  uint row = gl_GlobalInvocationID.y;\n"
        "  uint col = gl_GlobalInvocationID.x;\n"
        "  uint lr = gl_LocalInvocationID.y;\n"
        "  uint lc = gl_LocalInvocationID.x;\n"
        "  float sum = 0.0;\n"
        "  uint tiles = (N + 15u) / 16u;\n"
        "  for (uint t = 0u; t < tiles; t++) {\n"
        "    uint aCol = t * 16u + lc;\n"
        "    uint bRow = t * 16u + lr;\n"
        "    As[lr][lc] = (row < N && aCol < N) ? a[row * N + aCol] : 0.0;\n"
        "    Bs[lr][lc] = (bRow < N && col < N) ? b[bRow * N + col] : 0.0;\n"
        "    barrier();\n"
        "    for (uint k = 0u; k < 16u; k++) {\n"
        "      sum += As[lr][k] * Bs[k][lc];\n"
        "    }\n"
        "    barrier();\n"
        "  }\n"
        "  if (row < N && col < N) c[row * N + col] = sum;\n"
        "}\n";

    GLuint prog = build_program(use_tiled ? src_tiled : src_naive,
                                glCreateShader, glShaderSource, glCompileShader,
                                glGetShaderiv, glGetShaderInfoLog,
                                glCreateProgram, glAttachShader, glLinkProgram,
                                glGetProgramiv, glGetProgramInfoLog);
    glUseProgram(prog);

    const size_t bytes = (size_t)N * (size_t)N * sizeof(float);
    float *ha = (float *)malloc(bytes);
    float *hb = (float *)malloc(bytes);
    if (!ha || !hb) die("malloc failed");
    for (unsigned i = 0; i < N; i++) {
        for (unsigned j = 0; j < N; j++) {
            ha[(size_t)i * N + j] = (float)((i + 2 * j) % 17) * 0.25f;
            hb[(size_t)i * N + j] = (float)((2 * i - j + 34) % 19) * 0.125f;
        }
    }

    GLuint bufs[3];
    glGenBuffers(3, bufs);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[0]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)bytes, ha, 0x88E4 /*STATIC_DRAW*/);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[1]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)bytes, hb, 0x88E4);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[2]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)bytes, NULL, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, bufs[0]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, bufs[1]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, bufs[2]);

    GLint loc = glGetUniformLocation(prog, "N");
    glUniform1ui(loc, (GLuint)N);

    const GLuint gx = (N + 15u) / 16u;
    const GLuint gy = (N + 15u) / 16u;

    /* warmup */
    glDispatchCompute(gx, gy, 1);
    glFinish();
    GLenum err = glGetError();
    if (err) fprintf(stderr, "gpu_matrix: gl error after warmup: 0x%x\n", (unsigned)err);

    double t0 = now_sec();
    for (int p = 0; p < passes; p++) {
        glDispatchCompute(gx, gy, 1);
        glFinish();
    }
    double elapsed = now_sec() - t0;

    /* read back a corner for a checksum (keeps work observable) */
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[2]);
    float *out = (float *)glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)bytes, 0x0001 /*READ*/);
    double checksum = 0.0;
    if (out) {
        for (unsigned i = 0; i < N; i += 127) {
            for (unsigned j = 0; j < N; j += 131) {
                checksum += out[(size_t)i * N + j];
            }
        }
        glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
    }

    const double gflop = 2.0 * (double)N * (double)N * (double)N * (double)passes / 1e9;
    printf("kernel=%s N=%u passes=%d checksum=%.6f elapsed=%.3f gflop=%.2f gflops=%.2f\n",
           kernel, N, passes, checksum, elapsed, gflop, elapsed > 0 ? gflop / elapsed : 0.0);

    free(ha);
    free(hb);
    eglTerminate(dpy);
    gbm_device_destroy(gbm_dev);
    close(fd);
    return 0;
}
