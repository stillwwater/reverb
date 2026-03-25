#ifdef __x86_64__
#include <x86intrin.h>
#endif

#ifdef __AVX__
    typedef __m256 float8;
    #define FLOAT8 8

    #define float8_load  _mm256_loadu_ps
    #define float8_store _mm256_storeu_ps
    #define float8_set1  _mm256_set1_ps

    // arithmetic operators can be used normally with clang/GCC vector extensions
    // float8 c = a + b;

    // maybe fmadd order should be consistent with vec3_madd (a + b * c)
    #ifdef __FMA__
        #define float8_madd _mm256_fmadd_ps
    #else
        #define float8_madd(a, b, c) ((a) * (b) + (c))
    #endif
#endif

#ifdef __SSE__
    typedef __m128 float4;
    #define FLOAT4 4

    #define float4_load  _mm_loadu_ps
    #define float4_store _mm_storeu_ps
    #define float4_set1  _mm_set1_ps

    #ifdef __FMA__
        #define float4_madd _mm_fmadd_ps
    #else
        #define float4_madd(a, b, c) ((a) * (b) + (c))
    #endif
#endif

#ifdef __ARM_NEON__
    #include <arm_neon.h>
    typedef float32x4_t float4;
    #define FLOAT4 4

    #define float4_load  vld1q_f32
    #define float4_store vst1q_f32
    #define float4_set1  vdupq_n_f32

    #ifdef __ARM_FEATURE_FMA
        #define float4_madd(a, b, c) vfmaq_f32((c), (a), (b))
    #else
        #define float4_madd(a, b, c) vmlaq_f32((c), (a), (b))
    #endif
#endif

// Choose widest vector unit
#if FLOAT8
    typedef float8 floatN;
    #define FLOATN 8
    #define float_load  float8_load
    #define float_store float8_store
    #define float_set1  float8_set1
    #define float_madd  float8_madd

#elif FLOAT4
    typedef float4 floatN;
    #define FLOATN 4
    #define float_set1  float4_set1
    #define float_load  float4_load
    #define float_store float4_store
    #define float_madd  float4_madd

#else
    typedef float floatN;
    #define FLOATN 1

    #define float_load(x) (*(x))
    #define float_store(r, s) (*(r) = (s))
    #define float_set1(x) (x)

    #define float_madd(a, b, c) ((a) * (b) + (c))
    #define float_fsub(a, b, c)  ((a) * (b) - (c))
#endif
