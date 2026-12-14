/*
 * Copyright(c) 2019 Netflix, Inc.
 * Copyright(c) 2019 Intel Corporation
 * Copyright (c) 2016, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at https://www.aomedia.org/license. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at https://www.aomedia.org/license/patent-license.
 */

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <assert.h>
#include <math.h>
#include "temporal_filtering.h"
#include "compute_sad.h"
#include "motion_estimation.h"
#include "me_process.h"
#include "me_context.h"
#include "lambda_rate_tables.h"
#include "pic_analysis_process.h"
#include "md_process.h"
#include "av1me.h"
#ifdef ARCH_X86_64
#include <xmmintrin.h>
#endif
#include "object.h"
#include "enc_inter_prediction.h"
#include "svt_log.h"
#include <limits.h>
#include "pack_unpack_c.h"
#include "pic_operators.h"
#include "ac_bias.h"
#include "mode_decision.h"

#undef _MM_HINT_T2
#define _MM_HINT_T2 1

#include "pd_results.h"
#include "utility.h"

// clang-format off
static const uint32_t subblock_xy_16x16[N_16X16_BLOCKS][2] = {{0, 0},
                                                              {0, 1},
                                                              {0, 2},
                                                              {0, 3},
                                                              {1, 0},
                                                              {1, 1},
                                                              {1, 2},
                                                              {1, 3},
                                                              {2, 0},
                                                              {2, 1},
                                                              {2, 2},
                                                              {2, 3},
                                                              {3, 0},
                                                              {3, 1},
                                                              {3, 2},
                                                              {3, 3}};
static const uint32_t idx_32x32_to_idx_16x16[4][4]         = {
    {0, 1, 4, 5}, {2, 3, 6, 7}, {8, 9, 12, 13}, {10, 11, 14, 15}};

static const uint32_t subblock_xy_8x8[N_8X8_BLOCKS][2] = {
    {0, 0}, {0, 1}, {0, 2}, {0, 3}, {0, 4}, {0, 5}, {0, 6}, {0, 7},
    {1, 0}, {1, 1}, {1, 2}, {1, 3}, {1, 4}, {1, 5}, {1, 6}, {1, 7},
    {2, 0}, {2, 1}, {2, 2}, {2, 3}, {2, 4}, {2, 5}, {2, 6}, {2, 7},
    {3, 0}, {3, 1}, {3, 2}, {3, 3}, {3, 4}, {3, 5}, {3, 6}, {3, 7},
    {4, 0}, {4, 1}, {4, 2}, {4, 3}, {4, 4}, {4, 5}, {4, 6}, {4, 7},
    {5, 0}, {5, 1}, {5, 2}, {5, 3}, {5, 4}, {5, 5}, {5, 6}, {5, 7},
    {6, 0}, {6, 1}, {6, 2}, {6, 3}, {6, 4}, {6, 5}, {6, 6}, {6, 7},
    {7, 0}, {7, 1}, {7, 2}, {7, 3}, {7, 4}, {7, 5}, {7, 6}, {7, 7}
};

static const uint32_t idx_32x32_to_idx_8x8[4][4][4] = {
    { {0, 1, 8, 9}, {2, 3, 10, 11}, {16, 17, 24, 25}, {18, 19, 26, 27} },
    { {4, 5, 12, 13}, {6, 7, 14, 15}, {20, 21, 28, 29}, {22, 23, 30, 31} },
    { {32, 33, 40, 41}, {34, 35, 42, 43}, {48, 49, 56, 57}, {50, 51, 58, 59} },
    { {36, 37, 44, 45}, {38, 39, 46, 47}, {52, 53, 60, 61}, {54, 55, 62, 63} }
};
// clang-format on

int32_t svt_aom_get_frame_update_type(PictureParentControlSet* pcs);
#if DEBUG_SCALING
// save YUV to file - auxiliary function for debug
void save_YUV_to_file(char* filename, EbByte y_buffer, EbByte buffer_u, EbByte buffer_v, uint16_t width,
                      uint16_t height, uint16_t y_stride, uint16_t stride_u, uint16_t stride_v, uint16_t org_y,
                      uint16_t org_x, uint32_t ss_x, uint32_t ss_y) {
    FILE* fid;

    // save current source picture to a YUV file
    FOPEN(fid, filename, "wb");

    if (!fid) {
        SVT_LOG("Unable to open file %s to write.\n", "temp_picture.yuv");
    } else {
        // the source picture saved in the enchanced_picture_ptr contains a border in x and y dimensions
        EbByte pic_point = y_buffer + (org_y * y_stride) + org_x;
        for (int h = 0; h < height; h++) {
            fwrite(pic_point, 1, (size_t)width, fid);
            pic_point = pic_point + y_stride;
        }
        pic_point = buffer_u + ((org_y >> ss_y) * stride_u) + (org_x >> ss_x);
        for (int h = 0; h < (height >> ss_y); h++) {
            fwrite(pic_point, 1, (size_t)width >> ss_x, fid);
            pic_point = pic_point + stride_u;
        }
        pic_point = buffer_v + ((org_y >> ss_y) * stride_v) + (org_x >> ss_x);
        for (int h = 0; h < (height >> ss_y); h++) {
            fwrite(pic_point, 1, (size_t)width >> ss_x, fid);
            pic_point = pic_point + stride_v;
        }
        fclose(fid);
    }
}

// save YUV to file - auxiliary function for debug
void save_YUV_to_file_highbd(char* filename, uint16_t* y_buffer, uint16_t* buffer_u, uint16_t* buffer_v, uint16_t width,
                             uint16_t height, uint16_t y_stride, uint16_t stride_u, uint16_t stride_v, uint16_t org_y,
                             uint16_t org_x, uint32_t ss_x, uint32_t ss_y) {
    FILE* fid;

    // save current source picture to a YUV file
    FOPEN(fid, filename, "wb");

    if (!fid) {
        SVT_LOG("Unable to open file %s to write.\n", "temp_picture.yuv");
    } else {
        // the source picture saved in the enchanced_picture_ptr contains a border in x and y dimensions
        uint16_t* pic_point = y_buffer + (org_y * y_stride) + org_x;
        for (int h = 0; h < height; h++) {
            fwrite(pic_point, 2, (size_t)width, fid);
            pic_point = pic_point + y_stride;
        }
        pic_point = buffer_u + ((org_y >> ss_y) * stride_u) + (org_x >> ss_x);
        for (int h = 0; h < (height >> ss_y); h++) {
            fwrite(pic_point, 2, (size_t)width >> ss_x, fid);

            pic_point = pic_point + stride_u;
        }
        pic_point = buffer_v + ((org_y >> ss_y) * stride_v) + (org_x >> ss_x);
        for (int h = 0; h < (height >> ss_y); h++) {
            fwrite(pic_point, 2, (size_t)width >> ss_x, fid);
            pic_point = pic_point + stride_v;
        }
        fclose(fid);
    }
}
#endif

typedef struct {
    int16_t  x, y;
    uint64_t error;
} TfParentCost;

typedef struct {
    TfParentCost mv32_on_16;
    TfParentCost mv16_on_8;
    TfParentCost mv32_on_8;
} TfSplitCosts;

static void derive_tf_32x32_block_split_flag(MeContext* me_ctx, const TfSplitCosts costs[4]) {
    const uint32_t idx = me_ctx->idx_32x32;
    if (me_ctx->tf_32x32_block_error[idx] == INT_MAX) {
        me_ctx->tf_32x32_block_split_flag[idx] = 0;
        memset(me_ctx->tf_16x16_block_split_flag[idx], 0, sizeof(me_ctx->tf_16x16_block_split_flag[idx]));
        return;
    }

    uint64_t parent_error = 0;
    uint64_t split_error  = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t child = idx * 4 + i;
        bool           split = false;
        if (me_ctx->tf_ctrls.enable_8x8_pred) {
            uint64_t error = 0;
            for (int j = 0; j < 4; ++j) {
                error += me_ctx->tf_8x8_block_error[child * 4 + j];
            }
            split = costs[i].mv16_on_8.error >= 2 * error;
            if (split) {
                me_ctx->tf_16x16_block_error[child] = error;
            }
        }
        me_ctx->tf_16x16_block_split_flag[idx][i] = split;
        parent_error += split ? costs[i].mv32_on_8.error : costs[i].mv32_on_16.error;
        split_error += me_ctx->tf_16x16_block_error[child];
    }
    me_ctx->tf_32x32_block_split_flag[idx] = parent_error * 7 >= split_error * 8;
}

// Create and initialize all necessary ME context structures
static void create_me_context_and_picture_control(MotionEstimationContext_t* me_context_ptr,
                                                  PictureParentControlSet*   picture_control_set_ptr_frame,
                                                  PictureParentControlSet*   centre_pcs,
                                                  EbPictureBufferDesc* input_picture_ptr_central, int blk_row,
                                                  int blk_col) {
    // set reference picture for alt-refs
    me_context_ptr->me_ctx->alt_ref_reference_ptr = (EbPaReferenceObject*)
                                                        picture_control_set_ptr_frame->pa_ref_pic_wrapper->object_ptr;
    me_context_ptr->me_ctx->me_type = ME_MCTF;

    // set the buffers with the original, quarter and sixteenth pixels version of the source frame
    EbPaReferenceObject* src_object     = (EbPaReferenceObject*)centre_pcs->pa_ref_pic_wrapper->object_ptr;
    EbPictureBufferDesc* padded_pic_ptr = src_object->input_padded_pic;
    // Set 1/4 and 1/16 ME reference buffer(s); filtered or decimated
    EbPictureBufferDesc* quarter_pic_ptr   = src_object->quarter_downsampled_picture_ptr;
    EbPictureBufferDesc* sixteenth_pic_ptr = src_object->sixteenth_downsampled_picture_ptr;
    // Parts from MotionEstimationKernel()
    uint32_t b64_origin_x = (uint32_t)(blk_col * TF_BW);
    uint32_t b64_origin_y = (uint32_t)(blk_row * TF_BH);

    // Load the SB from the input to the intermediate SB buffer
    int buffer_index = (b64_origin_y)*input_picture_ptr_central->y_stride + b64_origin_x;

    // set search method
    me_context_ptr->me_ctx->hme_search_method = FULL_SAD_SEARCH;
#ifdef ARCH_X86_64
    {
        uint8_t* src_ptr    = &(padded_pic_ptr->y_buffer[buffer_index]);
        uint32_t b64_height = (input_picture_ptr_central->height - b64_origin_y) < BLOCK_SIZE_64
            ? input_picture_ptr_central->height - b64_origin_y
            : BLOCK_SIZE_64;
        //_MM_HINT_T0     //_MM_HINT_T1    //_MM_HINT_T2    //_MM_HINT_NTA
        uint32_t i;
        for (i = 0; i < b64_height; i++) {
            char const* p = (char const*)(src_ptr + i * padded_pic_ptr->y_stride);

            _mm_prefetch(p, _MM_HINT_T2);
        }
    }
#endif
    me_context_ptr->me_ctx->b64_src_ptr    = &(padded_pic_ptr->y_buffer[buffer_index]);
    me_context_ptr->me_ctx->b64_src_stride = padded_pic_ptr->y_stride;

    // Load the 1/4 decimated SB from the 1/4 decimated input to the 1/4 intermediate SB buffer
    // This is downsampled luma, independent of the chroma format. Quarter-area
    // pictures always halve both dimensions, including for 4:4:4 inputs.
    buffer_index = (b64_origin_y >> 1) * quarter_pic_ptr->y_stride + (b64_origin_x >> 1);

    me_context_ptr->me_ctx->quarter_b64_buffer        = &quarter_pic_ptr->y_buffer[buffer_index];
    me_context_ptr->me_ctx->quarter_b64_buffer_stride = quarter_pic_ptr->y_stride;

    // Load the 1/16 decimated SB from the 1/16 decimated input to the 1/16 intermediate SB buffer
    buffer_index = ((b64_origin_y >> 2)) * sixteenth_pic_ptr->y_stride + (b64_origin_x >> 2);

    me_context_ptr->me_ctx->sixteenth_b64_buffer        = &sixteenth_pic_ptr->y_buffer[buffer_index];
    me_context_ptr->me_ctx->sixteenth_b64_buffer_stride = sixteenth_pic_ptr->y_stride;
}

// Apply filtering to the central picture
void svt_aom_apply_filtering_central_c(MeContext* me_ctx, EbPictureBufferDesc* input_picture_ptr_central, EbByte* src,
                                       uint32_t** accum, uint16_t** count, uint16_t blk_width, uint16_t blk_height,
                                       uint32_t ss_x, uint32_t ss_y) {
    uint16_t blk_height_y  = blk_height;
    uint16_t blk_width_y   = blk_width;
    uint16_t blk_height_ch = blk_height >> ss_y;
    uint16_t blk_width_ch  = blk_width >> ss_x;
    uint16_t src_stride_y  = input_picture_ptr_central->y_stride;
    uint16_t src_stride_ch = src_stride_y >> ss_x;

    const int modifier = TF_PLANEWISE_FILTER_WEIGHT_SCALE;

    // Luma
    for (uint16_t k = 0, i = 0; i < blk_height_y; i++) {
        for (uint16_t j = 0; j < blk_width_y; j++) {
            accum[PLANE_Y][k] = modifier * src[PLANE_Y][i * src_stride_y + j];
            count[PLANE_Y][k] = modifier;
            ++k;
        }
    }

    // Chroma
    if (me_ctx->tf_chroma) {
        for (uint16_t k = 0, i = 0; i < blk_height_ch; i++) {
            for (uint16_t j = 0; j < blk_width_ch; j++) {
                accum[PLANE_U][k] = modifier * src[PLANE_U][i * src_stride_ch + j];
                count[PLANE_U][k] = modifier;

                accum[PLANE_V][k] = modifier * src[PLANE_V][i * src_stride_ch + j];
                count[PLANE_V][k] = modifier;
                ++k;
            }
        }
    }
}

// Apply filtering to the central picture
#if CONFIG_ENABLE_HIGH_BIT_DEPTH
void svt_aom_apply_filtering_central_highbd_c(MeContext* me_ctx, EbPictureBufferDesc* input_picture_ptr_central,
                                              uint16_t** src_16bit, uint32_t** accum, uint16_t** count,
                                              uint16_t blk_width, uint16_t blk_height, uint32_t ss_x, uint32_t ss_y) {
    uint16_t blk_height_y  = blk_height;
    uint16_t blk_width_y   = blk_width;
    uint16_t blk_height_ch = blk_height >> ss_y;
    uint16_t blk_width_ch  = blk_width >> ss_x;
    uint16_t src_stride_y  = input_picture_ptr_central->y_stride;
    uint16_t src_stride_ch = src_stride_y >> ss_x;

    const int modifier = TF_PLANEWISE_FILTER_WEIGHT_SCALE;

    // Luma
    for (uint16_t k = 0, i = 0; i < blk_height_y; i++) {
        for (uint16_t j = 0; j < blk_width_y; j++) {
            accum[PLANE_Y][k] = modifier * src_16bit[PLANE_Y][i * src_stride_y + j];
            count[PLANE_Y][k] = modifier;
            ++k;
        }
    }

    // Chroma
    if (me_ctx->tf_chroma) {
        for (uint16_t k = 0, i = 0; i < blk_height_ch; i++) {
            for (uint16_t j = 0; j < blk_width_ch; j++) {
                accum[PLANE_U][k] = modifier * src_16bit[PLANE_U][i * src_stride_ch + j];
                count[PLANE_U][k] = modifier;

                accum[PLANE_V][k] = modifier * src_16bit[PLANE_V][i * src_stride_ch + j];
                count[PLANE_V][k] = modifier;
                ++k;
            }
        }
    }
}
#endif

// clang-format off
//log1p(x) for x in [-1..6], step 1/32 values in Fixed Points shift 16
static const int32_t log1p_tab_fp16[] = {
    -2147483647 - 1,
    -227130,
    -181704,
    -155131,
    -136278,
    -121654,
    -109705,
    -99603,
    -90852,
    -83133,
    -76228,
    -69982,
    -64279,
    -59033,
    -54177,
    -49655,
    -45426,
    -41452,
    -37707,
    -34163,
    -30802,
    -27604,
    -24555,
    -21642,
    -18853,
    -16178,
    -13607,
    -11134,
    -8751,
    -6451,
    -4229,
    -2080,
    0,
    2016,
    3973,
    5872,
    7719,
    9514,
    11262,
    12964,
    14623,
    16242,
    17821,
    19363,
    20870,
    22342,
    23783,
    25192,
    26572,
    27923,
    29247,
    30545,
    31818,
    33066,
    34291,
    35494,
    36674,
    37834,
    38974,
    40095,
    41196,
    42279,
    43345,
    44394,
    45426,
    46442,
    47442,
    48428,
    49399,
    50355,
    51298,
    52228,
    53145,
    54049,
    54940,
    55820,
    56688,
    57545,
    58390,
    59225,
    60050,
    60864,
    61668,
    62462,
    63247,
    64023,
    64789,
    65547,
    66296,
    67036,
    67769,
    68493,
    69209,
    69917,
    70618,
    71312,
    71998,
    72677,
    73349,
    74015,
    74673,
    75326,
    75971,
    76611,
    77244,
    77871,
    78492,
    79108,
    79717,
    80321,
    80920,
    81513,
    82101,
    82683,
    83261,
    83833,
    84400,
    84963,
    85521,
    86074,
    86622,
    87166,
    87705,
    88240,
    88771,
    89297,
    89820,
    90338,
    90852,
    91362,
    91868,
    92370,
    92868,
    93363,
    93854,
    94341,
    94825,
    95305,
    95782,
    96255,
    96725,
    97191,
    97654,
    98114,
    98571,
    99024,
    99475,
    99922,
    100366,
    100808,
    101246,
    101681,
    102114,
    102544,
    102971,
    103395,
    103816,
    104235,
    104651,
    105065,
    105476,
    105884,
    106290,
    106693,
    107094,
    107492,
    107888,
    108282,
    108673,
    109062,
    109449,
    109833,
    110215,
    110595,
    110973,
    111348,
    111722,
    112093,
    112462,
    112830,
    113195,
    113558,
    113919,
    114278,
    114635,
    114990,
    115344,
    115695,
    116044,
    116392,
    116738,
    117082,
    117424,
    117765,
    118103,
    118440,
    118776,
    119109,
    119441,
    119771,
    120100,
    120426,
    120752,
    121075,
    121397,
    121718,
    122037,
    122354,
    122670,
    122984,
    123297,
    123608,
    123918,
    124227,
    124534,
    124839,
    125143,
    125446,
    125747,
    126047,
    126346,
    126643,
    126939,
    127233,
    127527,
};
// clang-format on

int32_t svt_aom_noise_log1p_fp16(int32_t noise_level_fp16) {
    int32_t base_fp16 = (65536 /*1:fp16*/ + noise_level_fp16);

    if (base_fp16 <= 0) {
        return (-2147483647 - 1) /*-MAX*/;
    } else if (base_fp16 < (458752) /*7:fp16*/) {
        //Aproximate value:
        int32_t id = base_fp16 >> 11; // //step 1/32 so multiple by 32 is reduce shift of 5
        FP_ASSERT(((size_t)id + 1) < sizeof(log1p_tab_fp16) / sizeof(log1p_tab_fp16[0]));
        int32_t rest     = base_fp16 & 0x7FF; //11 bits
        int32_t diff     = ((rest * (log1p_tab_fp16[id + 1] - log1p_tab_fp16[id])) >> 11);
        int32_t val_fp16 = log1p_tab_fp16[id] + diff; // + (rest*(log_tab_fp16[id + 1] - log_tab_fp16[id]))>>11;
        return val_fp16;
    } else {
        //approximation to line(fp16): y=1860*x + 116456
        FP_ASSERT((int64_t)(noise_level_fp16 >> 8) * 1860 < ((int64_t)1 << 31));
        return ((1860 * (noise_level_fp16 >> 8)) >> 8) + 116456;
    }
}

// decay_control * (0.7 + log1p(noise_level)), in fp10.
int32_t svt_aom_tf_n_decay_fp10(int32_t decay_control, int32_t noise_log1p_fp16) {
    const int32_t const_0dot7_fp16 = 45875; //0.7
    // An unreliable noise estimate (-1) gives log1p = INT32_MIN (-inf), which
    // would overflow here. Real estimates are never negative, so treat it as
    // no noise, like vmaf_get_noise_gate() does.
    return (decay_control * (const_0dot7_fp16 + AOMMAX(noise_log1p_fp16, 0))) / ((int32_t)1 << 6);
}

static inline void svt_av1_calculate_decay_factor(uint32_t* tf_decay_factor_fp16, int32_t luma_decay_fp10,
                                                  uint32_t q_decay_fp8, int decay_control_cu, int decay_control_cv,
                                                  const int32_t* noise_levels_log1p_fp16, const uint8_t shift_factor,
                                                  uint8_t tf_chroma) {
    const int plane_count = tf_chroma ? MAX_PLANES : 1;
    for (int plane = 0; plane < plane_count; ++plane) {
        int64_t decay = luma_decay_fp10;
        if (plane != PLANE_Y) {
            const int control = plane == PLANE_U ? decay_control_cu : decay_control_cv;
            decay             = svt_aom_tf_n_decay_fp10(control, noise_levels_log1p_fp16[plane]);
        }
        tf_decay_factor_fp16[plane] = (uint32_t)((decay * decay * q_decay_fp8) >> shift_factor);
    }
}

static bool tf_is_mostly_static(const uint8_t* src, int src_stride, const uint8_t* ref, int ref_stride) {
    int matches = 0;
    for (int y = 0; y < TF_BH; y += 8) {
        for (int x = 0; x < TF_BW; ++x) {
            matches += src[y * src_stride + x] == ref[y * ref_stride + x];
        }
    }
    return matches >= (TF_BW * TF_BH / 8) * 5 / 8;
}

// calculate TF shift based on 64x64 block error
static uint8_t calculate_tf_shift_factor(MeContext* ctx) {
    const uint64_t block_err = ctx->tf_64x64_block_error >> 12;
    // This conditional may benefit from further refinement
    if (block_err < LOW_ERROR_THRESHOLD) {
        return 14;
    } else if (block_err < MED_ERROR_THRESHOLD) {
        return 13;
    }
    return 12; // Default value
}

// clang-format off

// T[X] =  exp(-(X)/16)  for x in [0..7], step 1/16 values in Fixed Points shift 16
static const int32_t expf_tab_fp16[] = {
    65536, 61565, 57835, 54331, 51039, 47947, 45042, 42313, 39749, 37341, 35078, 32953, 30957,
    29081, 27319, 25664, 24109, 22648, 21276, 19987, 18776, 17638, 16570, 15566, 14623, 13737,
    12904, 12122, 11388, 10698, 10050, 9441,  8869,  8331,  7827,  7352,  6907,  6488,  6095,
    5726,  5379,  5053,  4747,  4459,  4189,  3935,  3697,  3473,  3262,  3065,  2879,  2704,
    2541,  2387,  2242,  2106,  1979,  1859,  1746,  1640,  1541,  1447,  1360,  1277,  1200,
    1127,  1059,  995,   934,   878,   824,   774,   728,   683,   642,   603,   566,   532,
    500,   470,   441,   414,   389,   366,   343,   323,   303,   285,   267,   251,   236,
    222,   208,   195,   184,   172,   162,   152,   143,   134,   126,   118,   111,   104,
    98,    92,    86,    81,    76,    72,    67,    63,    59,    56,    52,    49,    46,
    43,    41,    38,    36,    34,    31,    30,    28,    26,    24,    23,    21};

/*value [i:0-15] (sqrt((float)i)*65536.0*/
static const uint32_t sqrt_array_fp16[16] = {0,
                                             65536,
                                             92681,
                                             113511,
                                             131072,
                                             146542,
                                             160529,
                                             173391,
                                             185363,
                                             196608,
                                             207243,
                                             217358,
                                             227023,
                                             236293,
                                             245213,
                                             253819};

/*Calc sqrt linear max error 10%*/
static uint32_t sqrt_fast(uint32_t x) {
    if (x > 15) {
        const int log2_half = svt_log2f(x) >> 1;
        const int mul2      = log2_half << 1;
        int       base      = x >> (mul2 - 2);
        assert(base < 16);
        return sqrt_array_fp16[base] >> (17 - log2_half);
    }
    return sqrt_array_fp16[x] >> 16;
}
//exp(-x) for x in [0..7]
double svt_aom_expf_tab[] = {1,        0.904837, 0.818731, 0.740818, 0.67032,  0.606531, 0.548812, 0.496585,
                     0.449329, 0.40657,  0.367879, 0.332871, 0.301194, 0.272532, 0.246597, 0.22313,
                     0.201896, 0.182683, 0.165299, 0.149569, 0.135335, 0.122456, 0.110803, 0.100259,
                     0.090718, 0.082085, 0.074274, 0.067206, 0.06081,  0.055023, 0.049787, 0.045049,
                     0.040762, 0.036883, 0.033373, 0.030197, 0.027324, 0.024724, 0.022371, 0.020242,
                     0.018316, 0.016573, 0.014996, 0.013569, 0.012277, 0.011109, 0.010052, 0.009095,
                     0.00823,  0.007447, 0.006738, 0.006097, 0.005517, 0.004992, 0.004517, 0.004087,
                     0.003698, 0.003346, 0.003028, 0.002739, 0.002479, 0.002243, 0.002029, 0.001836,
                     0.001662, 0.001503, 0.00136,  0.001231, 0.001114, 0.001008, 0.000912, 0.000825,
                     0.000747, 0.000676, 0.000611, 0.000553, 0.0005,   0.000453, 0.00041,  0.000371,
                     0.000335
};
// clang-format on

/***************************************************************************************************
* Applies temporal filter plane by plane.
* Inputs:
*   y_src, u_src, v_src : Pointers to the frame to be filtered, which is used as
*                    reference to compute squared differece from the predictor.
*   block_width: Width of the block.
*   block_height: Height of the block
*   noise_levels: Pointer to the noise levels of the to-filter frame, estimated
*                 with each plane (in Y, U, V order).
*   y_pre, r_pre, v_pre: Pointers to the well-built predictors.
*   accum: Pointer to the pixel-wise accumulator for filtering.
*   count: Pointer to the pixel-wise counter fot filtering.
* Returns:
*   Nothing will be returned. But the content to which `accum` and `pred`
*   point will be modified.
***************************************************************************************************/
/* calculates SSE*/
static uint32_t calculate_squared_errors_sum(const uint8_t* s, int s_stride, const uint8_t* p, int p_stride,
                                             unsigned int w, unsigned int h) {
    unsigned int i, j;
    uint32_t     sum = 0;
    for (i = 0; i < h; i++) {
        for (j = 0; j < w; j++) {
            sum += SQR(s[i * s_stride + j] - p[i * p_stride + j]);
        }
    }
    return sum;
}

/* calculates SSE for 10bit*/
static uint32_t calculate_squared_errors_sum_highbd(const uint16_t* s, int s_stride, const uint16_t* p, int p_stride,
                                                    unsigned int w, unsigned int h, int shift_factor) {
    unsigned int i, j;
    uint32_t     sum = 0;
    for (i = 0; i < h; i++) {
        for (j = 0; j < w; j++) {
            sum += SQR(s[i * s_stride + j] - p[i * p_stride + j]);
        }
    }
    return (sum >> shift_factor);
}

/***************************************************************************************************
* Applies zero motion temporal filter plane by plane.
* Inputs:
*   y_src, u_src, v_src : Pointers to the frame to be filtered, which is used as
*                    reference to compute squared differece from the predictor.
*   block_width: Width of the block.
*   block_height: Height of the block
*   noise_levels: Pointer to the noise levels of the to-filter frame, estimated
*                 with each plane (in Y, U, V order).
*   y_pre, r_pre, v_pre: Pointers to the well-built predictors.
*   accum: Pointer to the pixel-wise accumulator for filtering.
*   count: Pointer to the pixel-wise counter fot filtering.
* Returns:
*   Nothing will be returned. But the content to which `accum` and `pred`
*   point will be modified.
***************************************************************************************************/
static void svt_av1_apply_zz_based_temporal_filter_planewise_medium_partial_c(
    MeContext* me_ctx, const uint8_t* y_pre, int y_pre_stride, unsigned int block_width, unsigned int block_height,
    uint32_t* y_accum, uint16_t* y_count, const uint32_t tf_decay_factor_fp16) {
    unsigned int i, j, subblock_idx;

    // Decay factors for non-local mean approach.
    // Larger noise -> larger filtering weight.
    int32_t idx_32x32 = me_ctx->tf_block_col + me_ctx->tf_block_row * 2;

    //Calculation for every quarter
    uint32_t block_error_fp8[4];

    if (me_ctx->tf_32x32_block_split_flag[idx_32x32]) {
        for (i = 0; i < 4; ++i) {
            block_error_fp8[i] = (uint32_t)(me_ctx->tf_16x16_block_error[idx_32x32 * 4 + i]);
        }
    } else {
        block_error_fp8[0] = block_error_fp8[1] = block_error_fp8[2] = block_error_fp8[3] =
            (uint32_t)(me_ctx->tf_32x32_block_error[idx_32x32] >> 2);
    }

    //Calculation for every quarter
    for (subblock_idx = 0; subblock_idx < 4; subblock_idx++) {
        uint32_t avg_err_fp10 = (block_error_fp8[subblock_idx]) << 2;
        FP_ASSERT((((int64_t)block_error_fp8[subblock_idx]) << 2) < ((int64_t)1 << 31));

        uint32_t scaled_diff16 = AOMMIN(
            /*((16*avg_err)<<8)*/ (avg_err_fp10) / AOMMAX((tf_decay_factor_fp16 >> 10), 1), 7 * 16);
        //int adjusted_weight = (int)(expf((float)(-scaled_diff)) * TF_WEIGHT_SCALE);
        uint32_t adjusted_weight = (expf_tab_fp16[scaled_diff16] * TF_WEIGHT_SCALE) >> 17;

        int x_offset = (subblock_idx % 2) * block_width / 2;
        int y_offset = (subblock_idx / 2) * block_height / 2;

        for (i = 0; i < block_height / 2; i++) {
            for (j = 0; j < block_width / 2; j++) {
                const int k           = (i + y_offset) * y_pre_stride + j + x_offset;
                const int pixel_value = y_pre[k];
                y_count[k] += adjusted_weight;
                y_accum[k] += adjusted_weight * pixel_value;
            }
        }
    }
}

void svt_av1_apply_zz_based_temporal_filter_planewise_medium_c(
    MeContext* me_ctx, const uint8_t* y_pre, int y_pre_stride, const uint8_t* u_pre, const uint8_t* v_pre,
    int uv_pre_stride, unsigned int block_width, unsigned int block_height, int ss_x, int ss_y, uint32_t* y_accum,
    uint16_t* y_count, uint32_t* u_accum, uint16_t* u_count, uint32_t* v_accum, uint16_t* v_count) {
    svt_av1_apply_zz_based_temporal_filter_planewise_medium_partial_c(me_ctx,
                                                                      y_pre,
                                                                      y_pre_stride,
                                                                      (unsigned int)block_width,
                                                                      (unsigned int)block_height,
                                                                      y_accum,
                                                                      y_count,
                                                                      me_ctx->tf_decay_factor_fp16[PLANE_Y]);
    if (me_ctx->tf_chroma) {
        svt_av1_apply_zz_based_temporal_filter_planewise_medium_partial_c(me_ctx,
                                                                          u_pre,
                                                                          uv_pre_stride,
                                                                          (unsigned int)block_width >> ss_x,
                                                                          (unsigned int)block_height >> ss_y,
                                                                          u_accum,
                                                                          u_count,
                                                                          me_ctx->tf_decay_factor_fp16[PLANE_U]);

        svt_av1_apply_zz_based_temporal_filter_planewise_medium_partial_c(me_ctx,
                                                                          v_pre,
                                                                          uv_pre_stride,
                                                                          (unsigned int)block_width >> ss_x,
                                                                          (unsigned int)block_height >> ss_y,
                                                                          v_accum,
                                                                          v_count,
                                                                          me_ctx->tf_decay_factor_fp16[PLANE_V]);
    }
}

/***************************************************************************************************
* Applies zero motion based temporal filter plane by plane for hbd
* Inputs:
*   y_src, u_src, v_src : Pointers to the frame to be filtered, which is used as
*                    reference to compute squared differece from the predictor.
*   block_width: Width of the block.
*   block_height: Height of the block
*   noise_levels: Pointer to the noise levels of the to-filter frame, estimated
*                 with each plane (in Y, U, V order).
*   y_pre, r_pre, v_pre: Pointers to the well-built predictors.
*   accum: Pointer to the pixel-wise accumulator for filtering.
*   count: Pointer to the pixel-wise counter fot filtering.
* Returns:
*   Nothing will be returned. But the content to which `accum` and `pred`
*   point will be modified.
***************************************************************************************************/
static void svt_av1_apply_zz_based_temporal_filter_planewise_medium_hbd_partial_c(
    MeContext* me_ctx, const uint16_t* y_pre, int y_pre_stride, unsigned int block_width, unsigned int block_height,
    uint32_t* y_accum, uint16_t* y_count, const uint32_t tf_decay_factor_fp16, uint32_t encoder_bit_depth) {
    unsigned int i, j, subblock_idx;
    // Decay factors for non-local mean approach.
    // Larger noise -> larger filtering weight.
    int idx_32x32 = me_ctx->tf_block_col + me_ctx->tf_block_row * 2;
    (void)encoder_bit_depth;

    //Calculation for every quarter
    uint32_t block_error_fp8[4];
    if (me_ctx->tf_32x32_block_split_flag[idx_32x32]) {
        for (i = 0; i < 4; ++i) {
            block_error_fp8[i] = (uint32_t)(me_ctx->tf_16x16_block_error[idx_32x32 * 4 + i] >> 4);
        }
    } else {
        block_error_fp8[0] = block_error_fp8[1] = block_error_fp8[2] = block_error_fp8[3] =
            (uint32_t)(me_ctx->tf_32x32_block_error[idx_32x32] >> 6);
    }

    //Calculation for every quarter
    for (subblock_idx = 0; subblock_idx < 4; subblock_idx++) {
        uint32_t avg_err_fp10 = (block_error_fp8[subblock_idx]) << 2;
        FP_ASSERT((((int64_t)block_error_fp8[subblock_idx]) << 2) < ((int64_t)1 << 31));

        uint32_t scaled_diff16 = AOMMIN(
            /*((16*avg_err)<<8)*/ (avg_err_fp10) / AOMMAX((tf_decay_factor_fp16 >> 10), 1), 7 * 16);
        //int adjusted_weight = (int)(expf((float)(-scaled_diff)) * TF_WEIGHT_SCALE);
        uint32_t adjusted_weight = (expf_tab_fp16[scaled_diff16] * TF_WEIGHT_SCALE) >> 17;

        int x_offset = (subblock_idx % 2) * block_width / 2;
        int y_offset = (subblock_idx / 2) * block_height / 2;

        for (i = 0; i < block_height / 2; i++) {
            for (j = 0; j < block_width / 2; j++) {
                const int k           = (i + y_offset) * y_pre_stride + j + x_offset;
                const int pixel_value = y_pre[k];
                y_count[k] += adjusted_weight;
                y_accum[k] += adjusted_weight * pixel_value;
            }
        }
    }
}

void svt_av1_apply_zz_based_temporal_filter_planewise_medium_hbd_c(
    MeContext* me_ctx, const uint16_t* y_pre, int y_pre_stride, const uint16_t* u_pre, const uint16_t* v_pre,
    int uv_pre_stride, unsigned int block_width, unsigned int block_height, int ss_x, int ss_y, uint32_t* y_accum,
    uint16_t* y_count, uint32_t* u_accum, uint16_t* u_count, uint32_t* v_accum, uint16_t* v_count,
    uint32_t encoder_bit_depth) {
    svt_av1_apply_zz_based_temporal_filter_planewise_medium_hbd_partial_c(me_ctx,
                                                                          y_pre,
                                                                          y_pre_stride,
                                                                          (unsigned int)block_width,
                                                                          (unsigned int)block_height,
                                                                          y_accum,
                                                                          y_count,
                                                                          me_ctx->tf_decay_factor_fp16[PLANE_Y],
                                                                          encoder_bit_depth);

    if (me_ctx->tf_chroma) {
        svt_av1_apply_zz_based_temporal_filter_planewise_medium_hbd_partial_c(me_ctx,
                                                                              u_pre,
                                                                              uv_pre_stride,
                                                                              (unsigned int)block_width >> ss_x,
                                                                              (unsigned int)block_height >> ss_y,
                                                                              u_accum,
                                                                              u_count,
                                                                              me_ctx->tf_decay_factor_fp16[PLANE_U],
                                                                              encoder_bit_depth);

        svt_av1_apply_zz_based_temporal_filter_planewise_medium_hbd_partial_c(me_ctx,
                                                                              v_pre,
                                                                              uv_pre_stride,
                                                                              (unsigned int)block_width >> ss_x,
                                                                              (unsigned int)block_height >> ss_y,
                                                                              v_accum,
                                                                              v_count,
                                                                              me_ctx->tf_decay_factor_fp16[PLANE_V],
                                                                              encoder_bit_depth);
    }
}

/***************************************************************************************************
* Applies temporal filter plane by plane.
* Inputs:
*   y_src, u_src, v_src : Pointers to the frame to be filtered, which is used as
*                    reference to compute squared differece from the predictor.
*   block_width: Width of the block.
*   block_height: Height of the block
*   noise_levels: Pointer to the noise levels of the to-filter frame, estimated
*                 with each plane (in Y, U, V order).
*   y_pre, r_pre, v_pre: Pointers to the well-built predictors.
*   accum: Pointer to the pixel-wise accumulator for filtering.
*   count: Pointer to the pixel-wise counter fot filtering.
* Returns:
*   Nothing will be returned. But the content to which `accum` and `pred`
*   point will be modified.
***************************************************************************************************/
static void svt_av1_apply_temporal_filter_planewise_medium_partial_c(
    MeContext* me_ctx, const uint8_t* y_src, int y_src_stride, const uint8_t* y_pre, int y_pre_stride,
    unsigned int block_width, unsigned int block_height, uint32_t* y_accum, uint16_t* y_count,
    uint32_t tf_decay_factor_fp16, uint32_t luma_window_error_quad_fp8[4], int is_chroma) {
    unsigned int i, j, subblock_idx;

    // Decay factors for non-local mean approach.
    // Larger noise -> larger filtering weight.
    int32_t idx_32x32 = me_ctx->tf_block_col + me_ctx->tf_block_row * 2;

    //double distance_threshold = (double)AOMMAX(me_ctx->tf_mv_dist_th * TF_SEARCH_DISTANCE_THRESHOLD, 1);
    uint32_t distance_threshold_fp16 = AOMMAX((me_ctx->tf_mv_dist_th << 16) / 10, 1 << 16);

    //Calculation for every quarter
    uint32_t  d_factor_fp8[4];
    uint32_t  block_error_fp8[4];
    uint32_t  chroma_window_error_quad_fp8[4];
    uint32_t* window_error_quad_fp8 = is_chroma ? chroma_window_error_quad_fp8 : luma_window_error_quad_fp8;

    if (me_ctx->tf_32x32_block_split_flag[idx_32x32]) {
        for (i = 0; i < 4; ++i) {
            int32_t col = me_ctx->tf_16x16_mv_x[idx_32x32 * 4 + i];
            int32_t row = me_ctx->tf_16x16_mv_y[idx_32x32 * 4 + i];
            //const float  distance = sqrtf((float)col*col + row*row);
            uint32_t distance_fp4 = sqrt_fast(((uint32_t)(col * col + row * row)) << 8);
            d_factor_fp8[i]       = AOMMAX((distance_fp4 << 12) / (distance_threshold_fp16 >> 8), 1 << 8);
            FP_ASSERT(me_ctx->tf_16x16_block_error[idx_32x32 * 4 + i] < ((uint64_t)1 << 31));
            //block_error[i] = (double)me_ctx->tf_16x16_block_error[idx_32x32 * 4 + i] / 256;
            block_error_fp8[i] = (uint32_t)(me_ctx->tf_16x16_block_error[idx_32x32 * 4 + i]);
        }
    } else {
        tf_decay_factor_fp16 <<= 1;
        int32_t col = me_ctx->tf_32x32_mv_x[idx_32x32];
        int32_t row = me_ctx->tf_32x32_mv_y[idx_32x32];

        uint32_t distance_fp4 = sqrt_fast(((uint32_t)(col * col + row * row)) << 8);
        //d_factor[0] = d_factor[1] = d_factor[2] = d_factor[3] = AOMMAX(distance / distance_threshold, 1);
        d_factor_fp8[0] = d_factor_fp8[1] = d_factor_fp8[2] = d_factor_fp8[3] = AOMMAX(
            (distance_fp4 << 12) / (distance_threshold_fp16 >> 8), 1 << 8);
        FP_ASSERT(me_ctx->tf_32x32_block_error[idx_32x32] < ((uint64_t)1 << 30));
        //block_error[0] = block_error[1] = block_error[2] = block_error[3] = (double)me_ctx->tf_32x32_block_error[idx_32x32] / 1024;
        block_error_fp8[0] = block_error_fp8[1] = block_error_fp8[2] = block_error_fp8[3] =
            (uint32_t)(me_ctx->tf_32x32_block_error[idx_32x32] >> 2);
    }
    const uint32_t bw_half = (block_width >> 1);
    const uint32_t bh_half = (block_height >> 1);
    uint32_t       sum;
    sum = calculate_squared_errors_sum(y_src, y_src_stride, y_pre, y_pre_stride, bw_half, bh_half);
    FP_ASSERT(sum <= (1 << (26)));
    window_error_quad_fp8[0] = (((sum << 4) / bw_half) << 4) / bh_half;

    sum = calculate_squared_errors_sum(y_src + bw_half, y_src_stride, y_pre + bw_half, y_pre_stride, bw_half, bh_half);
    FP_ASSERT(sum <= (1 << (26)));
    window_error_quad_fp8[1] = (((sum << 4) / bw_half) << 4) / bh_half;

    sum = calculate_squared_errors_sum(y_src + y_src_stride * (bh_half),
                                       y_src_stride,
                                       y_pre + y_pre_stride * (bh_half),
                                       y_pre_stride,
                                       bw_half,
                                       bh_half);
    FP_ASSERT(sum <= (1 << (26)));
    window_error_quad_fp8[2] = (((sum << 4) / bw_half) << 4) / bh_half;

    sum = calculate_squared_errors_sum(y_src + y_src_stride * (bh_half) + bw_half,
                                       y_src_stride,
                                       y_pre + y_pre_stride * (bh_half) + bw_half,
                                       y_pre_stride,
                                       bw_half,
                                       bh_half);
    FP_ASSERT(sum <= (1 << (26)));
    window_error_quad_fp8[3] = (((sum << 4) / bw_half) << 4) / bh_half;

    if (is_chroma) {
        for (i = 0; i < 4; ++i) {
            FP_ASSERT(((int64_t)window_error_quad_fp8[i] * 5 + luma_window_error_quad_fp8[i]) < ((int64_t)1 << 31));
            window_error_quad_fp8[i] = (window_error_quad_fp8[i] * 5 + luma_window_error_quad_fp8[i]) / 6;
        }
    }

    //Calculation for every quarter
    for (subblock_idx = 0; subblock_idx < 4; subblock_idx++) {
        FP_ASSERT(((int64_t)window_error_quad_fp8[subblock_idx] * TF_WINDOW_BLOCK_BALANCE_WEIGHT +
                   block_error_fp8[subblock_idx]) < ((int64_t)1 << 31));
        uint32_t combined_error_fp8 = (window_error_quad_fp8[subblock_idx] * TF_WINDOW_BLOCK_BALANCE_WEIGHT +
                                       block_error_fp8[subblock_idx]) /
            (TF_WINDOW_BLOCK_BALANCE_WEIGHT + 1);

        uint64_t avg_err_fp10 = (uint64_t)(combined_error_fp8 >> 3) * (d_factor_fp8[subblock_idx] >> 3);
        //double scaled_diff = AOMMIN(combined_error * d_factor[subblock_idx] / (FP2FLOAT(tf_decay_factor_fp16)), 7);
        uint32_t scaled_diff16 = (uint32_t)AOMMIN(
            /*((16*avg_err)<<8)*/ (avg_err_fp10) / AOMMAX((tf_decay_factor_fp16 >> 10), 1), 7 * 16);
        //int adjusted_weight = (int)(expf((float)(-scaled_diff)) * TF_WEIGHT_SCALE);
        uint32_t adjusted_weight = (expf_tab_fp16[scaled_diff16] * TF_WEIGHT_SCALE) >> 16;

        int x_offset = (subblock_idx % 2) * block_width / 2;
        int y_offset = (subblock_idx / 2) * block_height / 2;

        for (i = 0; i < block_height / 2; i++) {
            for (j = 0; j < block_width / 2; j++) {
                const int k           = (i + y_offset) * y_pre_stride + j + x_offset;
                const int pixel_value = y_pre[k];
                y_count[k] += adjusted_weight;
                y_accum[k] += adjusted_weight * pixel_value;
            }
        }
    }
}

void svt_av1_apply_temporal_filter_planewise_medium_c(MeContext* me_ctx, const uint8_t* y_src, int y_src_stride,
                                                      const uint8_t* y_pre, int y_pre_stride, const uint8_t* u_src,
                                                      const uint8_t* v_src, int uv_src_stride, const uint8_t* u_pre,
                                                      const uint8_t* v_pre, int uv_pre_stride, unsigned int block_width,
                                                      unsigned int block_height, int ss_x, int ss_y, uint32_t* y_accum,
                                                      uint16_t* y_count, uint32_t* u_accum, uint16_t* u_count,
                                                      uint32_t* v_accum, uint16_t* v_count) {
    uint32_t luma_window_error_quad_fp8[4];

    svt_av1_apply_temporal_filter_planewise_medium_partial_c(me_ctx,
                                                             y_src,
                                                             y_src_stride,
                                                             y_pre,
                                                             y_pre_stride,
                                                             (unsigned int)block_width,
                                                             (unsigned int)block_height,
                                                             y_accum,
                                                             y_count,
                                                             me_ctx->tf_decay_factor_fp16[PLANE_Y],
                                                             luma_window_error_quad_fp8,
                                                             0);
    if (me_ctx->tf_chroma) {
        svt_av1_apply_temporal_filter_planewise_medium_partial_c(me_ctx,
                                                                 u_src,
                                                                 uv_src_stride,
                                                                 u_pre,
                                                                 uv_pre_stride,
                                                                 (unsigned int)block_width >> ss_x,
                                                                 (unsigned int)block_height >> ss_y,
                                                                 u_accum,
                                                                 u_count,
                                                                 me_ctx->tf_decay_factor_fp16[PLANE_U],
                                                                 luma_window_error_quad_fp8,
                                                                 1);

        svt_av1_apply_temporal_filter_planewise_medium_partial_c(me_ctx,
                                                                 v_src,
                                                                 uv_src_stride,
                                                                 v_pre,
                                                                 uv_pre_stride,
                                                                 (unsigned int)block_width >> ss_x,
                                                                 (unsigned int)block_height >> ss_y,
                                                                 v_accum,
                                                                 v_count,
                                                                 me_ctx->tf_decay_factor_fp16[PLANE_V],
                                                                 luma_window_error_quad_fp8,
                                                                 1);
    }
}

/***************************************************************************************************
* Applies temporal filter plane by plane for hbd
* Inputs:
*   y_src, u_src, v_src : Pointers to the frame to be filtered, which is used as
*                    reference to compute squared differece from the predictor.
*   block_width: Width of the block.
*   block_height: Height of the block
*   noise_levels: Pointer to the noise levels of the to-filter frame, estimated
*                 with each plane (in Y, U, V order).
*   y_pre, r_pre, v_pre: Pointers to the well-built predictors.
*   accum: Pointer to the pixel-wise accumulator for filtering.
*   count: Pointer to the pixel-wise counter fot filtering.
* Returns:
*   Nothing will be returned. But the content to which `accum` and `pred`
*   point will be modified.
***************************************************************************************************/
static void svt_av1_apply_temporal_filter_planewise_medium_hbd_partial_c(
    MeContext* me_ctx, const uint16_t* y_src, int y_src_stride, const uint16_t* y_pre, int y_pre_stride,
    unsigned int block_width, unsigned int block_height, uint32_t* y_accum, uint16_t* y_count,
    uint32_t tf_decay_factor_fp16, uint32_t luma_window_error_quad_fp8[4], int is_chroma, uint32_t encoder_bit_depth) {
    unsigned int i, j, subblock_idx;
    // Decay factors for non-local mean approach.
    // Larger noise -> larger filtering weight.
    int idx_32x32    = me_ctx->tf_block_col + me_ctx->tf_block_row * 2;
    int shift_factor = ((encoder_bit_depth - 8) * 2);
    //const double distance_threshold = (double)AOMMAX(me_ctx->tf_mv_dist_th * TF_SEARCH_DISTANCE_THRESHOLD, 1);
    uint32_t distance_threshold_fp16 = AOMMAX((me_ctx->tf_mv_dist_th << 16) / 10, 1 << 16);

    //Calculation for every quarter
    uint32_t  d_factor_fp8[4];
    uint32_t  block_error_fp8[4];
    uint32_t  chroma_window_error_quad_fp8[4];
    uint32_t* window_error_quad_fp8 = is_chroma ? chroma_window_error_quad_fp8 : luma_window_error_quad_fp8;

    if (me_ctx->tf_32x32_block_split_flag[idx_32x32]) {
        for (i = 0; i < 4; ++i) {
            int32_t col = me_ctx->tf_16x16_mv_x[idx_32x32 * 4 + i];
            int32_t row = me_ctx->tf_16x16_mv_y[idx_32x32 * 4 + i];
            //const float  distance = sqrtf((float)col*col + row*row);
            uint32_t distance_fp4 = sqrt_fast(((uint32_t)(col * col + row * row)) << 8);
            //d_factor[i] = AOMMAX(distance / distance_threshold, 1);
            d_factor_fp8[i] = AOMMAX((distance_fp4 << 12) / (distance_threshold_fp16 >> 8), 1 << 8);
            FP_ASSERT(me_ctx->tf_16x16_block_error[idx_32x32 * 4 + i] < ((uint64_t)1 << 35));
            //block_error[i] = (double)(me_ctx->tf_16x16_block_error[idx_32x32 * 4 + i] >>4) / 256;
            block_error_fp8[i] = (uint32_t)(me_ctx->tf_16x16_block_error[idx_32x32 * 4 + i] >> 4);
        }
    } else {
        tf_decay_factor_fp16 <<= 1;
        int32_t col = me_ctx->tf_32x32_mv_x[idx_32x32];
        int32_t row = me_ctx->tf_32x32_mv_y[idx_32x32];
        //const float  distance = sqrtf((float)col*col + row*row);
        uint32_t distance_fp4 = sqrt_fast(((uint32_t)(col * col + row * row)) << 8);
        //d_factor[i] = AOMMAX(distance / distance_threshold, 1);
        d_factor_fp8[0] = d_factor_fp8[1] = d_factor_fp8[2] = d_factor_fp8[3] = AOMMAX(
            (distance_fp4 << 12) / (distance_threshold_fp16 >> 8), 1 << 8);
        FP_ASSERT(me_ctx->tf_32x32_block_error[idx_32x32] < ((uint64_t)1 << 35));
        //= (double)(me_ctx->tf_32x32_block_error[idx_32x32]>> 4) / 1024;
        block_error_fp8[0] = block_error_fp8[1] = block_error_fp8[2] = block_error_fp8[3] =
            (uint32_t)(me_ctx->tf_32x32_block_error[idx_32x32] >> 6);
    }
    const uint32_t bw_half = (block_width >> 1);
    const uint32_t bh_half = (block_height >> 1);
    uint32_t       sum;

    sum = calculate_squared_errors_sum_highbd(y_src, y_src_stride, y_pre, y_pre_stride, bw_half, bh_half, shift_factor);
    FP_ASSERT(sum <= (1 << (26)));
    window_error_quad_fp8[0] = (((sum << 4) / bw_half) << 4) / bh_half;

    sum = calculate_squared_errors_sum_highbd(
        y_src + bw_half, y_src_stride, y_pre + bw_half, y_pre_stride, bw_half, bh_half, shift_factor);
    FP_ASSERT(sum <= (1 << (26)));
    window_error_quad_fp8[1] = (((sum << 4) / bw_half) << 4) / bh_half;
    sum                      = calculate_squared_errors_sum_highbd(y_src + y_src_stride * (bh_half),
                                              y_src_stride,
                                              y_pre + y_pre_stride * (bh_half),
                                              y_pre_stride,
                                              bw_half,
                                              bh_half,
                                              shift_factor);
    FP_ASSERT(sum <= (1 << (26)));
    window_error_quad_fp8[2] = (((sum << 4) / bw_half) << 4) / bh_half;
    sum                      = calculate_squared_errors_sum_highbd(y_src + y_src_stride * (bh_half) + bw_half,
                                              y_src_stride,
                                              y_pre + y_pre_stride * (bh_half) + bw_half,
                                              y_pre_stride,
                                              bw_half,
                                              bh_half,
                                              shift_factor);
    FP_ASSERT(sum <= (1 << (26)));
    window_error_quad_fp8[3] = (((sum << 4) / bw_half) << 4) / bh_half;

    if (is_chroma) {
        for (i = 0; i < 4; ++i) {
            FP_ASSERT(((int64_t)window_error_quad_fp8[i] * 5 + luma_window_error_quad_fp8[i]) < ((int64_t)1 << 31));
            window_error_quad_fp8[i] = (window_error_quad_fp8[i] * 5 + luma_window_error_quad_fp8[i]) / 6;
        }
    }

    //Calculation for every quarter
    for (subblock_idx = 0; subblock_idx < 4; subblock_idx++) {
        FP_ASSERT(((int64_t)window_error_quad_fp8[subblock_idx] * TF_WINDOW_BLOCK_BALANCE_WEIGHT +
                   block_error_fp8[subblock_idx]) < ((int64_t)1 << 31));
        uint32_t combined_error_fp8 = (window_error_quad_fp8[subblock_idx] * TF_WINDOW_BLOCK_BALANCE_WEIGHT +
                                       block_error_fp8[subblock_idx]) /
            (TF_WINDOW_BLOCK_BALANCE_WEIGHT + 1);

        uint64_t avg_err_fp10 = (uint64_t)(combined_error_fp8 >> 3) * (d_factor_fp8[subblock_idx] >> 3);
        //double scaled_diff = AOMMIN(combined_error * d_factor[subblock_idx] / (FP2FLOAT(tf_decay_factor_fp16)), 7);
        uint32_t scaled_diff16 = (uint32_t)AOMMIN(
            /*((16*avg_err)<<8)*/ (avg_err_fp10) / AOMMAX((tf_decay_factor_fp16 >> 10), 1), 7 * 16);
        //int adjusted_weight = (int)(expf((float)(-scaled_diff)) * TF_WEIGHT_SCALE);
        uint32_t adjusted_weight = (expf_tab_fp16[scaled_diff16] * TF_WEIGHT_SCALE) >> 16;

        int x_offset = (subblock_idx % 2) * block_width / 2;
        int y_offset = (subblock_idx / 2) * block_height / 2;

        for (i = 0; i < block_height / 2; i++) {
            for (j = 0; j < block_width / 2; j++) {
                const int k           = (i + y_offset) * y_pre_stride + j + x_offset;
                const int pixel_value = y_pre[k];
                y_count[k] += adjusted_weight;
                y_accum[k] += adjusted_weight * pixel_value;
            }
        }
    }
}

void svt_av1_apply_temporal_filter_planewise_medium_hbd_c(
    MeContext* me_ctx, const uint16_t* y_src, int y_src_stride, const uint16_t* y_pre, int y_pre_stride,
    const uint16_t* u_src, const uint16_t* v_src, int uv_src_stride, const uint16_t* u_pre, const uint16_t* v_pre,
    int uv_pre_stride, unsigned int block_width, unsigned int block_height, int ss_x, int ss_y, uint32_t* y_accum,
    uint16_t* y_count, uint32_t* u_accum, uint16_t* u_count, uint32_t* v_accum, uint16_t* v_count,
    uint32_t encoder_bit_depth) {
    uint32_t luma_window_error_quad_fp8[4];

    svt_av1_apply_temporal_filter_planewise_medium_hbd_partial_c(me_ctx,
                                                                 y_src,
                                                                 y_src_stride,
                                                                 y_pre,
                                                                 y_pre_stride,
                                                                 (unsigned int)block_width,
                                                                 (unsigned int)block_height,
                                                                 y_accum,
                                                                 y_count,
                                                                 me_ctx->tf_decay_factor_fp16[PLANE_Y],
                                                                 luma_window_error_quad_fp8,
                                                                 0,
                                                                 encoder_bit_depth);

    if (me_ctx->tf_chroma) {
        svt_av1_apply_temporal_filter_planewise_medium_hbd_partial_c(me_ctx,
                                                                     u_src,
                                                                     uv_src_stride,
                                                                     u_pre,
                                                                     uv_pre_stride,
                                                                     (unsigned int)block_width >> ss_x,
                                                                     (unsigned int)block_height >> ss_y,
                                                                     u_accum,
                                                                     u_count,
                                                                     me_ctx->tf_decay_factor_fp16[PLANE_U],
                                                                     luma_window_error_quad_fp8,
                                                                     1,
                                                                     encoder_bit_depth);

        svt_av1_apply_temporal_filter_planewise_medium_hbd_partial_c(me_ctx,
                                                                     v_src,
                                                                     uv_src_stride,
                                                                     v_pre,
                                                                     uv_pre_stride,
                                                                     (unsigned int)block_width >> ss_x,
                                                                     (unsigned int)block_height >> ss_y,
                                                                     v_accum,
                                                                     v_count,
                                                                     me_ctx->tf_decay_factor_fp16[PLANE_V],
                                                                     luma_window_error_quad_fp8,
                                                                     1,
                                                                     encoder_bit_depth);
    }
}

/***************************************************************************************************
* Applies temporal filter for each block plane by plane. Passes the right inputs
* for 8 bit  and HBD path
* Inputs:
*   src : Pointer to the 8 bit frame to be filtered, which is used as
*                    reference to compute squared differece from the predictor.
*   src_16bit : Pointer to the hbd frame to be filtered, which is used as
*                    reference to compute squared differece from the predictor.
*   block_width: Width of the block.
*   block_height: Height of the block.
*   noise_levels: Pointer to the noise levels of the to-filter frame, estimated
*                 with each plane (in Y, U, V order).
*   pred: Pointers to the well-built 8 bit predictors.
*   pred_16bit: Pointers to the well-built hbd predictors.
*   accum: Pointer to the pixel-wise accumulator for filtering.
*   count: Pointer to the pixel-wise counter fot filtering.
* Returns:
*   Nothing will be returned. But the content to which `accum` and `pred`
*   point will be modified.
***************************************************************************************************/
static void apply_filtering_block_plane_wise(MeContext* me_ctx, int block_row, int block_col, EbByte* src,
                                             uint16_t** src_16bit, EbByte* pred, uint16_t** pred_16bit,
                                             uint32_t** accum, uint16_t** count, uint32_t* stride,
                                             uint32_t* stride_pred, int block_width, int block_height, uint32_t ss_x,
                                             uint32_t ss_y, uint32_t encoder_bit_depth) {
    int blk_h               = block_height;
    int blk_w               = block_width;
    int offset_src_buffer_Y = block_row * blk_h * stride[PLANE_Y] + block_col * blk_w;
    int offset_src_buffer_U = block_row * (blk_h >> ss_y) * stride[PLANE_U] + block_col * (blk_w >> ss_x);
    int offset_src_buffer_V = block_row * (blk_h >> ss_y) * stride[PLANE_V] + block_col * (blk_w >> ss_x);

    int offset_block_buffer_Y = block_row * blk_h * stride_pred[PLANE_Y] + block_col * blk_w;
    int offset_block_buffer_U = block_row * (blk_h >> ss_y) * stride_pred[PLANE_U] + block_col * (blk_w >> ss_x);
    int offset_block_buffer_V = block_row * (blk_h >> ss_y) * stride_pred[PLANE_V] + block_col * (blk_w >> ss_x);

    uint32_t* accum_ptr[MAX_PLANES];
    uint16_t* count_ptr[MAX_PLANES];

    accum_ptr[PLANE_Y] = accum[PLANE_Y] + offset_block_buffer_Y;
    accum_ptr[PLANE_U] = accum[PLANE_U] + offset_block_buffer_U;
    accum_ptr[PLANE_V] = accum[PLANE_V] + offset_block_buffer_V;

    count_ptr[PLANE_Y] = count[PLANE_Y] + offset_block_buffer_Y;
    count_ptr[PLANE_U] = count[PLANE_U] + offset_block_buffer_U;
    count_ptr[PLANE_V] = count[PLANE_V] + offset_block_buffer_V;

    if (SVT_EFFECTIVE_BIT_DEPTH(encoder_bit_depth) == 8) {
        uint8_t* pred_ptr[MAX_PLANES] = {
            pred[PLANE_Y] + offset_block_buffer_Y,
            pred[PLANE_U] + offset_block_buffer_U,
            pred[PLANE_V] + offset_block_buffer_V,
        };
        if (me_ctx->tf_ctrls.use_zz_based_filter) {
            svt_av1_apply_zz_based_temporal_filter_planewise_medium(me_ctx,
                                                                    pred_ptr[PLANE_Y],
                                                                    stride_pred[PLANE_Y],
                                                                    pred_ptr[PLANE_U],
                                                                    pred_ptr[PLANE_V],
                                                                    stride_pred[PLANE_U],
                                                                    (unsigned int)block_width,
                                                                    (unsigned int)block_height,
                                                                    ss_x,
                                                                    ss_y,
                                                                    accum_ptr[PLANE_Y],
                                                                    count_ptr[PLANE_Y],
                                                                    accum_ptr[PLANE_U],
                                                                    count_ptr[PLANE_U],
                                                                    accum_ptr[PLANE_V],
                                                                    count_ptr[PLANE_V]);
        } else {
            uint8_t* src_ptr[MAX_PLANES] = {
                ADD_OFFSET_OR_NULL(src[PLANE_Y], offset_src_buffer_Y),
                ADD_OFFSET_OR_NULL(src[PLANE_U], offset_src_buffer_U),
                ADD_OFFSET_OR_NULL(src[PLANE_V], offset_src_buffer_V),
            };
            svt_av1_apply_temporal_filter_planewise_medium(me_ctx,
                                                           src_ptr[PLANE_Y],
                                                           stride[PLANE_Y],
                                                           pred_ptr[PLANE_Y],
                                                           stride_pred[PLANE_Y],
                                                           src_ptr[PLANE_U],
                                                           src_ptr[PLANE_V],
                                                           stride[PLANE_U],
                                                           pred_ptr[PLANE_U],
                                                           pred_ptr[PLANE_V],
                                                           stride_pred[PLANE_U],
                                                           (unsigned int)block_width,
                                                           (unsigned int)block_height,
                                                           ss_x,
                                                           ss_y,
                                                           accum_ptr[PLANE_Y],
                                                           count_ptr[PLANE_Y],
                                                           accum_ptr[PLANE_U],
                                                           count_ptr[PLANE_U],
                                                           accum_ptr[PLANE_V],
                                                           count_ptr[PLANE_V]);
        }
    } else {
        uint16_t* pred_ptr_16bit[MAX_PLANES] = {
            pred_16bit[PLANE_Y] + offset_block_buffer_Y,
            pred_16bit[PLANE_U] + offset_block_buffer_U,
            pred_16bit[PLANE_V] + offset_block_buffer_V,
        };

        // Apply the temporal filtering strategy
        // TODO(any): avx2 version should also support high bit-depth.
        if (me_ctx->tf_ctrls.use_zz_based_filter) {
            svt_av1_apply_zz_based_temporal_filter_planewise_medium_hbd(me_ctx,
                                                                        pred_ptr_16bit[PLANE_Y],
                                                                        stride_pred[PLANE_Y],
                                                                        pred_ptr_16bit[PLANE_U],
                                                                        pred_ptr_16bit[PLANE_V],
                                                                        stride_pred[PLANE_U],
                                                                        (unsigned int)block_width,
                                                                        (unsigned int)block_height,
                                                                        ss_x,
                                                                        ss_y,
                                                                        accum_ptr[PLANE_Y],
                                                                        count_ptr[PLANE_Y],
                                                                        accum_ptr[PLANE_U],
                                                                        count_ptr[PLANE_U],
                                                                        accum_ptr[PLANE_V],
                                                                        count_ptr[PLANE_V],
                                                                        encoder_bit_depth);
        } else {
            uint16_t* src_ptr_16bit[MAX_PLANES] = {
                ADD_OFFSET_OR_NULL(src_16bit[PLANE_Y], offset_src_buffer_Y),
                ADD_OFFSET_OR_NULL(src_16bit[PLANE_U], offset_src_buffer_U),
                ADD_OFFSET_OR_NULL(src_16bit[PLANE_V], offset_src_buffer_V),
            };

            svt_av1_apply_temporal_filter_planewise_medium_hbd(me_ctx,
                                                               src_ptr_16bit[PLANE_Y],
                                                               stride[PLANE_Y],
                                                               pred_ptr_16bit[PLANE_Y],
                                                               stride_pred[PLANE_Y],
                                                               src_ptr_16bit[PLANE_U],
                                                               src_ptr_16bit[PLANE_V],
                                                               stride[PLANE_U],
                                                               pred_ptr_16bit[PLANE_U],
                                                               pred_ptr_16bit[PLANE_V],
                                                               stride_pred[PLANE_U],
                                                               (unsigned int)block_width,
                                                               (unsigned int)block_height,
                                                               ss_x,
                                                               ss_y,
                                                               accum_ptr[PLANE_Y],
                                                               count_ptr[PLANE_Y],
                                                               accum_ptr[PLANE_U],
                                                               count_ptr[PLANE_U],
                                                               accum_ptr[PLANE_V],
                                                               count_ptr[PLANE_V],
                                                               encoder_bit_depth);
        }
    }
}

/*
 * Perform compensation and compute variance for a single block; used in TF subpel search.
 * If the searched MV has a better distortion than the passed best_dist, update best_mv_x,
 * best_mv_y, and best_dist.
 */
static void svt_check_position(TF_SUBPEL_SEARCH_PARAMS* tf_sp_param, PictureParentControlSet* pcs, MeContext* me_ctx,
                               BlkStruct* blk_ptr, EbPictureBufferDesc* pic_ptr_ref,
                               EbPictureBufferDesc* prediction_ptr, EbByte* pred, uint16_t** pred_16bit,
                               uint32_t* stride_pred, EbByte* src, uint16_t** src_16bit, uint32_t* stride_src,
                               uint64_t* best_dist, int16_t* best_mv_x, int16_t* best_mv_y) {
    if (tf_sp_param->subpel_pel_mode >= 2 && tf_sp_param->xd != 0 && tf_sp_param->yd != 0) {
        return;
    }

    // If the best distortion is already 0, the new point cannot beat it, so no need to test
    if (*best_dist == 0) {
        return;
    }

    // If previously checked position is good enough then quit
    if (me_ctx->tf_subpel_early_exit_th) {
        uint64_t dist = *best_dist;
        if (dist <
            (((tf_sp_param->bsize * tf_sp_param->bsize) * me_ctx->tf_subpel_early_exit_th) << tf_sp_param->is_highbd)) {
            return;
        }
    }

    SequenceControlSet* scs = pcs->scs;
    Mv                  mv;
    mv.x = tf_sp_param->mv_x + tf_sp_param->xd;
    mv.y = tf_sp_param->mv_y + tf_sp_param->yd;

    svt_aom_simple_luma_unipred(scs,
                                scs->sf_identity,
                                tf_sp_param->interp_filters,
                                blk_ptr,
                                mv,
                                tf_sp_param->pu_origin_x,
                                tf_sp_param->pu_origin_y,
                                tf_sp_param->bsize,
                                tf_sp_param->bsize,
                                pic_ptr_ref,
                                prediction_ptr,
                                tf_sp_param->local_origin_x,
                                tf_sp_param->local_origin_y,
                                (uint8_t)tf_sp_param->encoder_bit_depth,
                                tf_sp_param->xd == 0 && tf_sp_param->yd == 0 ? tf_sp_param->subsampling_shift : 0);

    BlockSize block_size = BLOCK_64X64;
    switch (tf_sp_param->bsize) {
    case 64:
        block_size = tf_sp_param->subsampling_shift ? BLOCK_64X32 : BLOCK_64X64;
        break;
    case 32:
        block_size = tf_sp_param->subsampling_shift ? BLOCK_32X16 : BLOCK_32X32;
        break;
    case 16:
        block_size = tf_sp_param->subsampling_shift ? BLOCK_16X8 : BLOCK_16X16;
        break;
    case 8:
        block_size = tf_sp_param->subsampling_shift ? BLOCK_8X4 : BLOCK_8X8;
        break;
    default:
        assert(0);
    }
    uint64_t distortion;
    if (!tf_sp_param->is_highbd) {
        uint8_t* pred_y_ptr = pred[PLANE_Y] + tf_sp_param->bsize * tf_sp_param->idx_y * stride_pred[PLANE_Y] +
            tf_sp_param->bsize * tf_sp_param->idx_x;
        uint8_t* src_y_ptr = src[PLANE_Y] + tf_sp_param->bsize * tf_sp_param->idx_y * stride_src[PLANE_Y] +
            tf_sp_param->bsize * tf_sp_param->idx_x;
        const AomVarianceFnPtr* fn_ptr = &svt_aom_mefn_ptr[block_size];
        unsigned int            sse;
        distortion = fn_ptr->vf(pred_y_ptr,
                                stride_pred[PLANE_Y] << tf_sp_param->subsampling_shift,
                                src_y_ptr,
                                stride_src[PLANE_Y] << tf_sp_param->subsampling_shift,
                                &sse)
            << tf_sp_param->subsampling_shift;
    } else {
        uint16_t* pred_y_ptr = pred_16bit[PLANE_Y] + tf_sp_param->bsize * tf_sp_param->idx_y * stride_pred[PLANE_Y] +
            tf_sp_param->bsize * tf_sp_param->idx_x;
        uint16_t* src_y_ptr = src_16bit[PLANE_Y] + tf_sp_param->bsize * tf_sp_param->idx_y * stride_src[PLANE_Y] +
            tf_sp_param->bsize * tf_sp_param->idx_x;
        const AomVarianceFnPtr* fn_ptr = &svt_aom_mefn_ptr[block_size];

        unsigned int sse;

        distortion = fn_ptr->vf_hbd_10(CONVERT_TO_BYTEPTR(pred_y_ptr),
                                       stride_pred[PLANE_Y] << tf_sp_param->subsampling_shift,
                                       CONVERT_TO_BYTEPTR(src_y_ptr),
                                       stride_src[PLANE_Y] << tf_sp_param->subsampling_shift,
                                       &sse)
            << tf_sp_param->subsampling_shift;
    }

    // If the new point is better than the old, update MV and distortion
    if (distortion < *best_dist) {
        *best_dist = distortion;
        *best_mv_x = mv.x;
        *best_mv_y = mv.y;
    }
}

static inline int tf_sigma_q8(int noise_log1p_fp16) {
    const int log_q8 = AOMMIN(384, AOMMAX(noise_log1p_fp16, 0) >> 8);
    return (log_q8 << 9) / (512 - log_q8);
}

static bool tf_zero_motion_texture_matches(const TF_SUBPEL_SEARCH_PARAMS* sp, EbByte* src, uint16_t** src16,
                                           int src_stride, EbByte* pred, uint16_t** pred16, int pred_stride,
                                           int noise_log1p_fp16) {
    const int  size   = sp->bsize;
    const bool hbd    = sp->is_highbd;
    int64_t    dot    = 0;
    int64_t    energy = 0;
    for (int y = 0; y < size - 2; y += 2) {
        const int row = sp->local_origin_y + y;
        const int a   = row * src_stride + sp->local_origin_x;
        const int b   = row * pred_stride + sp->local_origin_x;
        for (int x = 0; x < size - 2; x += 2) {
            const int i  = a + x;
            const int j  = b + x;
            const int s  = hbd ? src16[PLANE_Y][i] : src[PLANE_Y][i];
            const int p  = hbd ? pred16[PLANE_Y][j] : pred[PLANE_Y][j];
            const int sx = (hbd ? src16[PLANE_Y][i + 2] : src[PLANE_Y][i + 2]) - s;
            const int px = (hbd ? pred16[PLANE_Y][j + 2] : pred[PLANE_Y][j + 2]) - p;
            const int sy = (hbd ? src16[PLANE_Y][i + 2 * src_stride] : src[PLANE_Y][i + 2 * src_stride]) - s;
            const int py = (hbd ? pred16[PLANE_Y][j + 2 * pred_stride] : pred[PLANE_Y][j + 2 * pred_stride]) - p;
            dot += sx * px + sy * py;
            energy += sx * sx + sy * sy + px * px + py * py;
        }
    }
    const int     sigma_q8     = tf_sigma_q8(noise_log1p_fp16);
    const int     count        = (size / 2 - 1) * (size / 2 - 1);
    const int64_t noise_energy = ((int64_t)sigma_q8 * sigma_q8 * count) >> (hbd ? 9 : 13);
    return 8 * AOMMAX(dot, 0) + noise_energy >= energy;
}

/*
 * Perform subpel search for a given block.  The starting MV is passed as
 * (best_mv_x, best_mv_y).  The starting point will always be searched, so the
 * starting distortion (passed through best_dist) can be MAX.
 */
static void tf_subpel_search(TF_SUBPEL_SEARCH_PARAMS* tf_sp_param, PictureParentControlSet* pcs, MeContext* me_ctx,
                             BlkStruct* blk_ptr, EbPictureBufferDesc* pic_ptr_ref, EbPictureBufferDesc* prediction_ptr,
                             EbByte* pred, uint16_t** pred_16bit, uint32_t* stride_pred, EbByte* src,
                             uint16_t** src_16bit, uint32_t* stride_src, uint64_t* best_dist, int16_t* best_mv_x,
                             int16_t* best_mv_y, TfParentCost* parent, TfParentCost* ancestor) {
    const uint32_t bs = tf_sp_param->bsize;
    const bool check_zero = bs >= 32 && (*best_mv_x || *best_mv_y);
    // Check centre position
    tf_sp_param->subpel_pel_mode = pcs->tf_ctrls.half_pel_mode;
    tf_sp_param->mv_x            = *best_mv_x;
    tf_sp_param->mv_y            = *best_mv_y;
    tf_sp_param->xd              = 0;
    tf_sp_param->yd              = 0;
    svt_check_position(tf_sp_param,
                       pcs,
                       me_ctx,
                       blk_ptr,
                       pic_ptr_ref,
                       prediction_ptr,
                       pred,
                       pred_16bit,
                       stride_pred,
                       src,
                       src_16bit,
                       stride_src,
                       best_dist,
                       best_mv_x,
                       best_mv_y);

    // Perform 1/2 Pel MV Refinement
    if (pcs->tf_ctrls.half_pel_mode) {
        tf_sp_param->subpel_pel_mode = pcs->tf_ctrls.half_pel_mode;
        tf_sp_param->mv_x            = *best_mv_x;
        tf_sp_param->mv_y            = *best_mv_y;
        for (signed short i = -4; i <= 4; i = i + 4) {
            for (signed short j = -4; j <= 4; j = j + 4) {
                if (i == 0 && j == 0) { // point already searched
                    continue;
                }

                tf_sp_param->xd = i;
                tf_sp_param->yd = j;
                svt_check_position(tf_sp_param,
                                   pcs,
                                   me_ctx,
                                   blk_ptr,
                                   pic_ptr_ref,
                                   prediction_ptr,
                                   pred,
                                   pred_16bit,
                                   stride_pred,
                                   src,
                                   src_16bit,
                                   stride_src,
                                   best_dist,
                                   best_mv_x,
                                   best_mv_y);
            }
        }
    }

    // Perform 1/4 Pel MV Refinement
    if (pcs->tf_ctrls.quarter_pel_mode) {
        tf_sp_param->subpel_pel_mode = pcs->tf_ctrls.quarter_pel_mode;
        tf_sp_param->mv_x            = *best_mv_x;
        tf_sp_param->mv_y            = *best_mv_y;
        for (signed short i = -2; i <= 2; i = i + 2) {
            for (signed short j = -2; j <= 2; j = j + 2) {
                if (i == 0 && j == 0) { // point already searched
                    continue;
                }

                tf_sp_param->xd = i;
                tf_sp_param->yd = j;
                svt_check_position(tf_sp_param,
                                   pcs,
                                   me_ctx,
                                   blk_ptr,
                                   pic_ptr_ref,
                                   prediction_ptr,
                                   pred,
                                   pred_16bit,
                                   stride_pred,
                                   src,
                                   src_16bit,
                                   stride_src,
                                   best_dist,
                                   best_mv_x,
                                   best_mv_y);
            }
        }
    }

    // Perform 1/8 Pel MV Refinement
    if (pcs->tf_ctrls.eight_pel_mode) {
        tf_sp_param->subpel_pel_mode = pcs->tf_ctrls.eight_pel_mode;
        tf_sp_param->mv_x            = *best_mv_x;
        tf_sp_param->mv_y            = *best_mv_y;
        for (signed short i = -1; i <= 1; i++) {
            for (signed short j = -1; j <= 1; j++) {
                if (i == 0 && j == 0) { // point already searched
                    continue;
                }

                tf_sp_param->xd = i;
                tf_sp_param->yd = j;
                svt_check_position(tf_sp_param,
                                   pcs,
                                   me_ctx,
                                   blk_ptr,
                                   pic_ptr_ref,
                                   prediction_ptr,
                                   pred,
                                   pred_16bit,
                                   stride_pred,
                                   src,
                                   src_16bit,
                                   stride_src,
                                   best_dist,
                                   best_mv_x,
                                   best_mv_y);
            }
        }
    }
    if (check_zero && (*best_mv_x || *best_mv_y)) {
        tf_sp_param->mv_x  = 0;
        tf_sp_param->mv_y  = 0;
        tf_sp_param->xd    = 0;
        tf_sp_param->yd    = 0;
        uint64_t zero_dist = *best_dist;
        int16_t  zero_x = 0, zero_y = 0;
        svt_check_position(tf_sp_param,
                           pcs,
                           me_ctx,
                           blk_ptr,
                           pic_ptr_ref,
                           prediction_ptr,
                           pred,
                           pred_16bit,
                           stride_pred,
                           src,
                           src_16bit,
                           stride_src,
                           &zero_dist,
                           &zero_x,
                           &zero_y);
        if (zero_dist * 2 < *best_dist && zero_dist <= 30 * bs * bs &&
            tf_zero_motion_texture_matches(
                tf_sp_param, src, src_16bit, stride_src[PLANE_Y], pred, pred_16bit, stride_pred[PLANE_Y],
                pcs->noise_levels_log1p_fp16[PLANE_Y])) {
            *best_dist = zero_dist;
            *best_mv_x = 0;
            *best_mv_y = 0;
        }
    }
    TfParentCost* candidates[] = {parent, ancestor};
    for (int i = 0; i < 2 && candidates[i]; ++i) {
        TfParentCost* cost  = candidates[i];
        uint64_t      error = *best_dist;
        if (cost->x != *best_mv_x || cost->y != *best_mv_y) {
            tf_sp_param->mv_x = cost->x;
            tf_sp_param->mv_y = cost->y;
            tf_sp_param->xd = tf_sp_param->yd = 0;
            error                             = INT_MAX;
            int16_t x = cost->x, y = cost->y;
            svt_check_position(tf_sp_param,
                               pcs,
                               me_ctx,
                               blk_ptr,
                               pic_ptr_ref,
                               prediction_ptr,
                               pred,
                               pred_16bit,
                               stride_pred,
                               src,
                               src_16bit,
                               stride_src,
                               &error,
                               &x,
                               &y);
        }
        cost->error += error;
        if (cost == parent && ancestor && ancestor->x == cost->x && ancestor->y == cost->y) {
            ancestor->error += error;
            break;
        }
    }
}

static void tf_64x64_sub_pel_search(PictureParentControlSet* pcs, MeContext* me_ctx, PictureParentControlSet* pcs_ref,
                                    EbPictureBufferDesc* pic_ptr_ref, EbByte* pred, uint16_t** pred_16bit,
                                    uint32_t* stride_pred, EbByte* src, uint16_t** src_16bit, uint32_t* stride_src,
                                    uint32_t sb_origin_x, uint32_t sb_origin_y, uint32_t ss_x, int encoder_bit_depth) {
    InterpFilters interp_filters;
    if (me_ctx->tf_ctrls.use_2tap) {
        interp_filters = av1_make_interp_filters(BILINEAR, BILINEAR);
    } else {
        interp_filters = av1_make_interp_filters(EIGHTTAP_REGULAR, EIGHTTAP_REGULAR);
    }

    bool        is_highbd = (SVT_EFFECTIVE_BIT_DEPTH(encoder_bit_depth) == 8) ? (uint8_t)false : (uint8_t)true;
    BlkStruct   blk_struct;
    MacroBlockD av1xd;
    blk_struct.av1xd = &av1xd;
    EbPictureBufferDesc reference_ptr;
    EbPictureBufferDesc prediction_ptr;

    prediction_ptr.border   = 0;
    prediction_ptr.y_stride = TF_BW;
    prediction_ptr.u_stride = (uint16_t)TF_BW >> ss_x;
    prediction_ptr.v_stride = (uint16_t)TF_BW >> ss_x;
    if (!is_highbd) {
        assert(src[PLANE_Y] != NULL);
        assert(IMPLIES(me_ctx->tf_chroma, src[PLANE_U] != NULL));
        assert(IMPLIES(me_ctx->tf_chroma, src[PLANE_V] != NULL));
        prediction_ptr.y_buffer = pred[PLANE_Y];
        prediction_ptr.u_buffer = pred[PLANE_U];
        prediction_ptr.v_buffer = pred[PLANE_V];
    } else {
        assert(src_16bit[PLANE_Y] != NULL);
        assert(IMPLIES(me_ctx->tf_chroma, src_16bit[PLANE_U] != NULL));
        assert(IMPLIES(me_ctx->tf_chroma, src_16bit[PLANE_V] != NULL));
        prediction_ptr.y_buffer = (uint8_t*)pred_16bit[PLANE_Y];
        prediction_ptr.u_buffer = (uint8_t*)pred_16bit[PLANE_U];
        prediction_ptr.v_buffer = (uint8_t*)pred_16bit[PLANE_V];
        reference_ptr.y_buffer  = (uint8_t*)ADD_OFFSET_OR_NULL(
            pcs_ref->altref_buffer_highbd[PLANE_Y],
            pic_ptr_ref->border + (pic_ptr_ref->y_stride * pic_ptr_ref->border));
        reference_ptr.u_buffer = (uint8_t*)ADD_OFFSET_OR_NULL(
            pcs_ref->altref_buffer_highbd[PLANE_U],
            (pic_ptr_ref->border >> ss_x) + (pic_ptr_ref->u_stride * (pic_ptr_ref->border >> ss_x)));
        reference_ptr.v_buffer = (uint8_t*)ADD_OFFSET_OR_NULL(
            pcs_ref->altref_buffer_highbd[PLANE_V],
            (pic_ptr_ref->border >> ss_x) + (pic_ptr_ref->v_stride * (pic_ptr_ref->border >> ss_x)));
        reference_ptr.border           = pic_ptr_ref->border;
        reference_ptr.y_stride         = pic_ptr_ref->y_stride;
        reference_ptr.u_stride         = pic_ptr_ref->u_stride;
        reference_ptr.v_stride         = pic_ptr_ref->v_stride;
        reference_ptr.width            = pic_ptr_ref->width;
        reference_ptr.height           = pic_ptr_ref->height;
        reference_ptr.y_buffer_bit_inc = NULL;
        reference_ptr.u_buffer_bit_inc = NULL;
        reference_ptr.v_buffer_bit_inc = NULL;
    }
    uint32_t bsize = 64;

    uint16_t local_origin_x = 0;
    uint16_t local_origin_y = 0;
    uint16_t pu_origin_x    = sb_origin_x + local_origin_x;
    uint16_t pu_origin_y    = sb_origin_y + local_origin_y;
    int32_t  mirow          = pu_origin_y >> MI_SIZE_LOG2;
    int32_t  micol          = pu_origin_x >> MI_SIZE_LOG2;

    blk_struct.av1xd->mb_to_top_edge    = -(int32_t)((mirow * MI_SIZE) * 8);
    blk_struct.av1xd->mb_to_bottom_edge = ((pcs->av1_cm->mi_rows - mi_size_high[BLOCK_64X64] - mirow) * MI_SIZE) * 8;
    blk_struct.av1xd->mb_to_left_edge   = -(int32_t)((micol * MI_SIZE) * 8);
    blk_struct.av1xd->mb_to_right_edge  = ((pcs->av1_cm->mi_cols - mi_size_wide[BLOCK_64X64] - micol) * MI_SIZE) * 8;
    BlkStruct* blk_ptr                  = &blk_struct;

    // Set the starting MV and distortion
    me_ctx->tf_64x64_block_error = INT_MAX;
    me_ctx->tf_64x64_mv_x        = (me_ctx->tf_use_pred_64x64_only_th == (uint8_t)~0)
               ? me_ctx->search_results[0][0].hme_sc_x * 8
               : (_MVXT(me_ctx->p_best_mv64x64[0])) * 8;
    me_ctx->tf_64x64_mv_y        = (me_ctx->tf_use_pred_64x64_only_th == (uint8_t)~0)
               ? me_ctx->search_results[0][0].hme_sc_y * 8
               : (_MVYT(me_ctx->p_best_mv64x64[0])) * 8;

    TF_SUBPEL_SEARCH_PARAMS tf_sp_param;
    tf_sp_param.subsampling_shift = pcs->tf_ctrls.sub_sampling_shift;
    tf_sp_param.interp_filters    = (uint32_t)interp_filters;
    tf_sp_param.pu_origin_x       = pu_origin_x;
    tf_sp_param.pu_origin_y       = pu_origin_y;
    tf_sp_param.local_origin_x    = local_origin_x;
    tf_sp_param.local_origin_y    = local_origin_y;
    tf_sp_param.bsize             = bsize;
    tf_sp_param.is_highbd         = is_highbd;
    tf_sp_param.encoder_bit_depth = encoder_bit_depth;
    tf_sp_param.idx_x             = 0;
    tf_sp_param.idx_y             = 0;

    // Check centre position
    tf_subpel_search(&tf_sp_param,
                     pcs,
                     me_ctx,
                     blk_ptr,
                     !is_highbd ? pic_ptr_ref : &reference_ptr,
                     &prediction_ptr,
                     pred,
                     pred_16bit,
                     stride_pred,
                     src,
                     src_16bit,
                     stride_src,
                     &me_ctx->tf_64x64_block_error,
                     &me_ctx->tf_64x64_mv_x,
                     &me_ctx->tf_64x64_mv_y,
                     NULL,
                     NULL);
}

static void tf_32x32_sub_pel_search(PictureParentControlSet* pcs, MeContext* me_ctx, PictureParentControlSet* pcs_ref,
                                    EbPictureBufferDesc* pic_ptr_ref, EbByte* pred, uint16_t** pred_16bit,
                                    uint32_t* stride_pred, EbByte* src, uint16_t** src_16bit, uint32_t* stride_src,
                                    uint32_t sb_origin_x, uint32_t sb_origin_y, uint32_t ss_x, int encoder_bit_depth,
                                    TfParentCost* parent) {
    InterpFilters interp_filters;
    if (me_ctx->tf_ctrls.use_2tap) {
        interp_filters = av1_make_interp_filters(BILINEAR, BILINEAR);
    } else {
        interp_filters = av1_make_interp_filters(EIGHTTAP_REGULAR, EIGHTTAP_REGULAR);
    }

    bool        is_highbd = (SVT_EFFECTIVE_BIT_DEPTH(encoder_bit_depth) == 8) ? (uint8_t)false : (uint8_t)true;
    BlkStruct   blk_struct;
    MacroBlockD av1xd;
    blk_struct.av1xd = &av1xd;
    EbPictureBufferDesc reference_ptr;
    EbPictureBufferDesc prediction_ptr;

    prediction_ptr.border   = 0;
    prediction_ptr.y_stride = TF_BW;
    prediction_ptr.u_stride = (uint16_t)TF_BW >> ss_x;
    prediction_ptr.v_stride = (uint16_t)TF_BW >> ss_x;
    if (!is_highbd) {
        assert(src[PLANE_Y] != NULL);
        assert(IMPLIES(me_ctx->tf_chroma, src[PLANE_U] != NULL));
        assert(IMPLIES(me_ctx->tf_chroma, src[PLANE_V] != NULL));
        prediction_ptr.y_buffer = pred[PLANE_Y];
        prediction_ptr.u_buffer = pred[PLANE_U];
        prediction_ptr.v_buffer = pred[PLANE_V];
    } else {
        assert(src_16bit[PLANE_Y] != NULL);
        assert(IMPLIES(me_ctx->tf_chroma, src_16bit[PLANE_U] != NULL));
        assert(IMPLIES(me_ctx->tf_chroma, src_16bit[PLANE_V] != NULL));
        prediction_ptr.y_buffer = (uint8_t*)pred_16bit[PLANE_Y];
        prediction_ptr.u_buffer = (uint8_t*)pred_16bit[PLANE_U];
        prediction_ptr.v_buffer = (uint8_t*)pred_16bit[PLANE_V];
        reference_ptr.y_buffer  = (uint8_t*)ADD_OFFSET_OR_NULL(
            pcs_ref->altref_buffer_highbd[PLANE_Y],
            pic_ptr_ref->border + (pic_ptr_ref->y_stride * pic_ptr_ref->border));
        reference_ptr.u_buffer = (uint8_t*)ADD_OFFSET_OR_NULL(
            pcs_ref->altref_buffer_highbd[PLANE_U],
            (pic_ptr_ref->border >> ss_x) + (pic_ptr_ref->u_stride * (pic_ptr_ref->border >> ss_x)));
        reference_ptr.v_buffer = (uint8_t*)ADD_OFFSET_OR_NULL(
            pcs_ref->altref_buffer_highbd[PLANE_V],
            (pic_ptr_ref->border >> ss_x) + (pic_ptr_ref->v_stride * (pic_ptr_ref->border >> ss_x)));
        reference_ptr.border           = pic_ptr_ref->border;
        reference_ptr.y_stride         = pic_ptr_ref->y_stride;
        reference_ptr.u_stride         = pic_ptr_ref->u_stride;
        reference_ptr.v_stride         = pic_ptr_ref->v_stride;
        reference_ptr.width            = pic_ptr_ref->width;
        reference_ptr.height           = pic_ptr_ref->height;
        reference_ptr.y_buffer_bit_inc = NULL;
        reference_ptr.u_buffer_bit_inc = NULL;
        reference_ptr.v_buffer_bit_inc = NULL;
    }
    uint32_t bsize          = 32;
    uint32_t idx_32x32      = me_ctx->idx_32x32;
    uint32_t idx_x          = idx_32x32 & 0x1;
    uint32_t idx_y          = idx_32x32 >> 1;
    uint16_t local_origin_x = idx_x * bsize;
    uint16_t local_origin_y = idx_y * bsize;
    uint16_t pu_origin_x    = sb_origin_x + local_origin_x;
    uint16_t pu_origin_y    = sb_origin_y + local_origin_y;
    int32_t  mirow          = pu_origin_y >> MI_SIZE_LOG2;
    int32_t  micol          = pu_origin_x >> MI_SIZE_LOG2;

    blk_struct.av1xd->mb_to_top_edge    = -(int32_t)((mirow * MI_SIZE) * 8);
    blk_struct.av1xd->mb_to_bottom_edge = ((pcs->av1_cm->mi_rows - mi_size_high[BLOCK_32X32] - mirow) * MI_SIZE) * 8;
    blk_struct.av1xd->mb_to_left_edge   = -(int32_t)((micol * MI_SIZE) * 8);
    blk_struct.av1xd->mb_to_right_edge  = ((pcs->av1_cm->mi_cols - mi_size_wide[BLOCK_32X32] - micol) * MI_SIZE) * 8;
    BlkStruct* blk_ptr                  = &blk_struct;

    const uint32_t mv_index = idx_32x32;
    // Set starting MV and distortion
    // AV1 MVs are always in 1/8th pel precision.
    me_ctx->tf_32x32_block_error[idx_32x32] = INT_MAX;
    me_ctx->tf_32x32_mv_x[idx_32x32]        = (_MVXT(me_ctx->p_best_mv32x32[mv_index])) * 8;
    me_ctx->tf_32x32_mv_y[idx_32x32]        = (_MVYT(me_ctx->p_best_mv32x32[mv_index])) * 8;

    TF_SUBPEL_SEARCH_PARAMS tf_sp_param;
    tf_sp_param.subsampling_shift = pcs->tf_ctrls.sub_sampling_shift;
    tf_sp_param.interp_filters    = (uint32_t)interp_filters;
    tf_sp_param.pu_origin_x       = pu_origin_x;
    tf_sp_param.pu_origin_y       = pu_origin_y;
    tf_sp_param.local_origin_x    = local_origin_x;
    tf_sp_param.local_origin_y    = local_origin_y;
    tf_sp_param.bsize             = bsize;
    tf_sp_param.is_highbd         = is_highbd;
    tf_sp_param.encoder_bit_depth = encoder_bit_depth;
    tf_sp_param.idx_x             = idx_x;
    tf_sp_param.idx_y             = idx_y;

    // Perform subpel search for this block
    tf_subpel_search(&tf_sp_param,
                     pcs,
                     me_ctx,
                     blk_ptr,
                     !is_highbd ? pic_ptr_ref : &reference_ptr,
                     &prediction_ptr,
                     pred,
                     pred_16bit,
                     stride_pred,
                     src,
                     src_16bit,
                     stride_src,
                     &me_ctx->tf_32x32_block_error[me_ctx->idx_32x32],
                     &me_ctx->tf_32x32_mv_x[idx_32x32],
                     &me_ctx->tf_32x32_mv_y[idx_32x32],
                     parent,
                     NULL);
}

static void tf_16x16_sub_pel_search(PictureParentControlSet* pcs, MeContext* me_ctx, PictureParentControlSet* pcs_ref,
                                    EbPictureBufferDesc* pic_ptr_ref, EbByte* pred, uint16_t** pred_16bit,
                                    uint32_t* stride_pred, EbByte* src, uint16_t** src_16bit, uint32_t* stride_src,
                                    uint32_t sb_origin_x, uint32_t sb_origin_y, uint32_t ss_x, int encoder_bit_depth,
                                    TfSplitCosts costs[4]) {
    InterpFilters interp_filters = av1_make_interp_filters(EIGHTTAP_REGULAR, EIGHTTAP_REGULAR);

    bool is_highbd = (SVT_EFFECTIVE_BIT_DEPTH(encoder_bit_depth) == 8) ? (uint8_t)false : (uint8_t)true;

    BlkStruct   blk_ptr;
    MacroBlockD av1xd;
    blk_ptr.av1xd = &av1xd;

    EbPictureBufferDesc reference_ptr;
    EbPictureBufferDesc prediction_ptr;

    prediction_ptr.border   = 0;
    prediction_ptr.y_stride = TF_BW;
    prediction_ptr.u_stride = (uint16_t)TF_BW >> ss_x;
    prediction_ptr.v_stride = (uint16_t)TF_BW >> ss_x;

    if (!is_highbd) {
        assert(src[PLANE_Y] != NULL);
        assert(IMPLIES(me_ctx->tf_chroma, src[PLANE_U] != NULL));
        assert(IMPLIES(me_ctx->tf_chroma, src[PLANE_V] != NULL));
        prediction_ptr.y_buffer = pred[PLANE_Y];
        prediction_ptr.u_buffer = pred[PLANE_U];
        prediction_ptr.v_buffer = pred[PLANE_V];
    } else {
        assert(src_16bit[PLANE_Y] != NULL);
        assert(IMPLIES(me_ctx->tf_chroma, src_16bit[PLANE_U] != NULL));
        assert(IMPLIES(me_ctx->tf_chroma, src_16bit[PLANE_V] != NULL));
        prediction_ptr.y_buffer = (uint8_t*)pred_16bit[PLANE_Y];
        prediction_ptr.u_buffer = (uint8_t*)pred_16bit[PLANE_U];
        prediction_ptr.v_buffer = (uint8_t*)pred_16bit[PLANE_V];

        reference_ptr.y_buffer = (uint8_t*)(pcs_ref->altref_buffer_highbd[PLANE_Y] + pic_ptr_ref->border +
                                            (pic_ptr_ref->y_stride * pic_ptr_ref->border));
        reference_ptr.u_buffer = (uint8_t*)(pcs_ref->altref_buffer_highbd[PLANE_U] + (pic_ptr_ref->border >> ss_x) +
                                            (pic_ptr_ref->u_stride * (pic_ptr_ref->border >> ss_x)));
        reference_ptr.v_buffer = (uint8_t*)(pcs_ref->altref_buffer_highbd[PLANE_V] + (pic_ptr_ref->border >> ss_x) +
                                            (pic_ptr_ref->v_stride * (pic_ptr_ref->border >> ss_x)));
        reference_ptr.border   = pic_ptr_ref->border;
        reference_ptr.y_stride = pic_ptr_ref->y_stride;
        reference_ptr.u_stride = pic_ptr_ref->u_stride;
        reference_ptr.v_stride = pic_ptr_ref->v_stride;
        reference_ptr.width    = pic_ptr_ref->width;
        reference_ptr.height   = pic_ptr_ref->height;
        reference_ptr.y_buffer_bit_inc = NULL;
        reference_ptr.u_buffer_bit_inc = NULL;
        reference_ptr.v_buffer_bit_inc = NULL;
    }

    uint32_t bsize     = 16;
    uint32_t idx_32x32 = me_ctx->idx_32x32;
    for (uint32_t idx_16x16 = 0; idx_16x16 < 4; idx_16x16++) {
        uint32_t pu_index = idx_32x32_to_idx_16x16[idx_32x32][idx_16x16];

        uint32_t idx_y          = subblock_xy_16x16[pu_index][0];
        uint32_t idx_x          = subblock_xy_16x16[pu_index][1];
        uint16_t local_origin_x = idx_x * bsize;
        uint16_t local_origin_y = idx_y * bsize;
        uint16_t pu_origin_x    = sb_origin_x + local_origin_x;
        uint16_t pu_origin_y    = sb_origin_y + local_origin_y;
        int32_t  mirow          = pu_origin_y >> MI_SIZE_LOG2;
        int32_t  micol          = pu_origin_x >> MI_SIZE_LOG2;

        blk_ptr.av1xd->mb_to_top_edge    = -(int32_t)((mirow * MI_SIZE) * 8);
        blk_ptr.av1xd->mb_to_bottom_edge = ((pcs->av1_cm->mi_rows - mi_size_high[BLOCK_16X16] - mirow) * MI_SIZE) * 8;
        blk_ptr.av1xd->mb_to_left_edge   = -(int32_t)((micol * MI_SIZE) * 8);
        blk_ptr.av1xd->mb_to_right_edge  = ((pcs->av1_cm->mi_cols - mi_size_wide[BLOCK_16X16] - micol) * MI_SIZE) * 8;

        TF_SUBPEL_SEARCH_PARAMS tf_sp_param;
        tf_sp_param.subsampling_shift = pcs->tf_ctrls.sub_sampling_shift;
        tf_sp_param.interp_filters    = (uint32_t)interp_filters;
        tf_sp_param.pu_origin_x       = pu_origin_x;
        tf_sp_param.pu_origin_y       = pu_origin_y;
        tf_sp_param.local_origin_x    = local_origin_x;
        tf_sp_param.local_origin_y    = local_origin_y;
        tf_sp_param.bsize             = bsize;
        tf_sp_param.is_highbd         = is_highbd;
        tf_sp_param.encoder_bit_depth = encoder_bit_depth;
        tf_sp_param.idx_x             = idx_x;
        tf_sp_param.idx_y             = idx_y;

        const uint32_t mv_index = tab16x16[pu_index];
        // Set starting MV and distortion
        me_ctx->tf_16x16_block_error[idx_32x32 * 4 + idx_16x16] = INT_MAX;
        // AV1 MVs are always in 1/8th pel precision.
        me_ctx->tf_16x16_mv_x[idx_32x32 * 4 + idx_16x16] = (_MVXT(me_ctx->p_best_mv16x16[mv_index])) * 8;
        me_ctx->tf_16x16_mv_y[idx_32x32 * 4 + idx_16x16] = (_MVYT(me_ctx->p_best_mv16x16[mv_index])) * 8;

        costs[idx_16x16].mv32_on_16 = (TfParentCost){
            me_ctx->tf_32x32_mv_x[idx_32x32], me_ctx->tf_32x32_mv_y[idx_32x32], 0};

        // Perform subpel search for the block
        tf_subpel_search(&tf_sp_param,
                         pcs,
                         me_ctx,
                         &blk_ptr,
                         !is_highbd ? pic_ptr_ref : &reference_ptr,
                         &prediction_ptr,
                         pred,
                         pred_16bit,
                         stride_pred,
                         src,
                         src_16bit,
                         stride_src,
                         &me_ctx->tf_16x16_block_error[idx_32x32 * 4 + idx_16x16],
                         &me_ctx->tf_16x16_mv_x[idx_32x32 * 4 + idx_16x16],
                         &me_ctx->tf_16x16_mv_y[idx_32x32 * 4 + idx_16x16],
                         &costs[idx_16x16].mv32_on_16,
                         NULL);
    }
}

static void tf_8x8_sub_pel_search(PictureParentControlSet* pcs, MeContext* me_ctx, PictureParentControlSet* pcs_ref,
                                  EbPictureBufferDesc* pic_ptr_ref, EbByte* pred, uint16_t** pred_16bit,
                                  uint32_t* stride_pred, EbByte* src, uint16_t** src_16bit, uint32_t* stride_src,
                                  uint32_t sb_origin_x, uint32_t sb_origin_y, uint32_t ss_x, int encoder_bit_depth,
                                  TfSplitCosts costs[4]) {
    InterpFilters interp_filters = av1_make_interp_filters(EIGHTTAP_REGULAR, EIGHTTAP_REGULAR);

    bool is_highbd = (SVT_EFFECTIVE_BIT_DEPTH(encoder_bit_depth) == 8) ? (uint8_t)false : (uint8_t)true;

    BlkStruct   blk_ptr;
    MacroBlockD av1xd;
    blk_ptr.av1xd = &av1xd;

    EbPictureBufferDesc reference_ptr;
    EbPictureBufferDesc prediction_ptr;

    prediction_ptr.border   = 0;
    prediction_ptr.y_stride = TF_BW;
    prediction_ptr.u_stride = (uint16_t)TF_BW >> ss_x;
    prediction_ptr.v_stride = (uint16_t)TF_BW >> ss_x;

    if (!is_highbd) {
        assert(src[PLANE_Y] != NULL);
        assert(IMPLIES(me_ctx->tf_chroma, src[PLANE_U] != NULL));
        assert(IMPLIES(me_ctx->tf_chroma, src[PLANE_V] != NULL));
        prediction_ptr.y_buffer = pred[PLANE_Y];
        prediction_ptr.u_buffer = pred[PLANE_U];
        prediction_ptr.v_buffer = pred[PLANE_V];
    } else {
        assert(src_16bit[PLANE_Y] != NULL);
        assert(IMPLIES(me_ctx->tf_chroma, src_16bit[PLANE_U] != NULL));
        assert(IMPLIES(me_ctx->tf_chroma, src_16bit[PLANE_V] != NULL));
        prediction_ptr.y_buffer = (uint8_t*)pred_16bit[PLANE_Y];
        prediction_ptr.u_buffer = (uint8_t*)pred_16bit[PLANE_U];
        prediction_ptr.v_buffer = (uint8_t*)pred_16bit[PLANE_V];

        reference_ptr.y_buffer = (uint8_t*)(pcs_ref->altref_buffer_highbd[PLANE_Y] + pic_ptr_ref->border +
                                            (pic_ptr_ref->y_stride * pic_ptr_ref->border));
        reference_ptr.u_buffer = (uint8_t*)(pcs_ref->altref_buffer_highbd[PLANE_U] + (pic_ptr_ref->border >> ss_x) +
                                            (pic_ptr_ref->u_stride * (pic_ptr_ref->border >> ss_x)));
        reference_ptr.v_buffer = (uint8_t*)(pcs_ref->altref_buffer_highbd[PLANE_V] + (pic_ptr_ref->border >> ss_x) +
                                            (pic_ptr_ref->v_stride * (pic_ptr_ref->border >> ss_x)));
        reference_ptr.border   = pic_ptr_ref->border;
        reference_ptr.y_stride = pic_ptr_ref->y_stride;
        reference_ptr.u_stride = pic_ptr_ref->u_stride;
        reference_ptr.v_stride = pic_ptr_ref->v_stride;
        reference_ptr.width    = pic_ptr_ref->width;
        reference_ptr.height   = pic_ptr_ref->height;
        reference_ptr.y_buffer_bit_inc = NULL;
        reference_ptr.u_buffer_bit_inc = NULL;
        reference_ptr.v_buffer_bit_inc = NULL;
    }

    uint32_t bsize     = 8;
    uint32_t idx_32x32 = me_ctx->idx_32x32;
    for (uint32_t idx_16x16 = 0; idx_16x16 < 4; idx_16x16++) {
        const uint32_t child       = idx_32x32 * 4 + idx_16x16;
        costs[idx_16x16].mv16_on_8 = (TfParentCost){me_ctx->tf_16x16_mv_x[child], me_ctx->tf_16x16_mv_y[child], 0};
        costs[idx_16x16].mv32_on_8 = (TfParentCost){
            me_ctx->tf_32x32_mv_x[idx_32x32], me_ctx->tf_32x32_mv_y[idx_32x32], 0};
        for (uint32_t idx_8x8 = 0; idx_8x8 < 4; idx_8x8++) {
            uint32_t pu_index = idx_32x32_to_idx_8x8[idx_32x32][idx_16x16][idx_8x8];

            uint32_t idx_y          = subblock_xy_8x8[pu_index][0];
            uint32_t idx_x          = subblock_xy_8x8[pu_index][1];
            uint16_t local_origin_x = idx_x * bsize;
            uint16_t local_origin_y = idx_y * bsize;
            uint16_t pu_origin_x    = sb_origin_x + local_origin_x;
            uint16_t pu_origin_y    = sb_origin_y + local_origin_y;
            int32_t  mirow          = pu_origin_y >> MI_SIZE_LOG2;
            int32_t  micol          = pu_origin_x >> MI_SIZE_LOG2;

            blk_ptr.av1xd->mb_to_top_edge    = -(int32_t)((mirow * MI_SIZE) * 8);
            blk_ptr.av1xd->mb_to_bottom_edge = ((pcs->av1_cm->mi_rows - mi_size_high[BLOCK_8X8] - mirow) * MI_SIZE) * 8;
            blk_ptr.av1xd->mb_to_left_edge   = -(int32_t)((micol * MI_SIZE) * 8);
            blk_ptr.av1xd->mb_to_right_edge  = ((pcs->av1_cm->mi_cols - mi_size_wide[BLOCK_8X8] - micol) * MI_SIZE) * 8;

            TF_SUBPEL_SEARCH_PARAMS tf_sp_param;
            tf_sp_param.subsampling_shift = pcs->tf_ctrls.sub_sampling_shift;
            tf_sp_param.interp_filters    = (uint32_t)interp_filters;
            tf_sp_param.pu_origin_x       = pu_origin_x;
            tf_sp_param.pu_origin_y       = pu_origin_y;
            tf_sp_param.local_origin_x    = local_origin_x;
            tf_sp_param.local_origin_y    = local_origin_y;
            tf_sp_param.bsize             = bsize;
            tf_sp_param.is_highbd         = is_highbd;
            tf_sp_param.encoder_bit_depth = encoder_bit_depth;
            tf_sp_param.idx_x             = idx_x;
            tf_sp_param.idx_y             = idx_y;

            const uint32_t mv_index = tab8x8[pu_index];
            // Set starting MV and distortion
            me_ctx->tf_8x8_block_error[idx_32x32 * 16 + 4 * idx_16x16 + idx_8x8] = INT_MAX;
            // AV1 MVs are always in 1/8th pel precision.
            me_ctx->tf_8x8_mv_x[idx_32x32 * 16 + 4 * idx_16x16 + idx_8x8] = (_MVXT(me_ctx->p_best_mv8x8[mv_index])) * 8;
            me_ctx->tf_8x8_mv_y[idx_32x32 * 16 + 4 * idx_16x16 + idx_8x8] = (_MVYT(me_ctx->p_best_mv8x8[mv_index])) * 8;

            // Search subpel for this block
            tf_subpel_search(&tf_sp_param,
                             pcs,
                             me_ctx,
                             &blk_ptr,
                             !is_highbd ? pic_ptr_ref : &reference_ptr,
                             &prediction_ptr,
                             pred,
                             pred_16bit,
                             stride_pred,
                             src,
                             src_16bit,
                             stride_src,
                             &me_ctx->tf_8x8_block_error[idx_32x32 * 16 + 4 * idx_16x16 + idx_8x8],
                             &me_ctx->tf_8x8_mv_x[idx_32x32 * 16 + 4 * idx_16x16 + idx_8x8],
                             &me_ctx->tf_8x8_mv_y[idx_32x32 * 16 + 4 * idx_16x16 + idx_8x8],
                             &costs[idx_16x16].mv16_on_8,
                             &costs[idx_16x16].mv32_on_8);
        }
    }
}

static void tf_64x64_inter_prediction(PictureParentControlSet* pcs, MeContext* me_ctx, PictureParentControlSet* pcs_ref,
                                      EbPictureBufferDesc* pic_ptr_ref, EbByte* pred, uint16_t** pred_16bit,
                                      uint32_t sb_origin_x, uint32_t sb_origin_y, uint32_t ss_x,
                                      int encoder_bit_depth) {
    SequenceControlSet* scs            = pcs->scs;
    const InterpFilters interp_filters = av1_make_interp_filters(MULTITAP_SHARP, MULTITAP_SHARP);

    bool is_highbd = (SVT_EFFECTIVE_BIT_DEPTH(encoder_bit_depth) == 8) ? (uint8_t)false : (uint8_t)true;

    BlkStruct   blk_ptr;
    MacroBlockD av1xd;
    blk_ptr.av1xd = &av1xd;

    EbPictureBufferDesc reference_ptr;
    EbPictureBufferDesc prediction_ptr;

    prediction_ptr.border   = 0;
    prediction_ptr.y_stride = TF_BW;
    prediction_ptr.u_stride = (uint16_t)TF_BW >> ss_x;
    prediction_ptr.v_stride = (uint16_t)TF_BW >> ss_x;

    if (!is_highbd) {
        prediction_ptr.y_buffer = pred[PLANE_Y];
        prediction_ptr.u_buffer = pred[PLANE_U];
        prediction_ptr.v_buffer = pred[PLANE_V];
    } else {
        prediction_ptr.y_buffer = (uint8_t*)pred_16bit[PLANE_Y];
        prediction_ptr.u_buffer = (uint8_t*)pred_16bit[PLANE_U];
        prediction_ptr.v_buffer = (uint8_t*)pred_16bit[PLANE_V];
        reference_ptr.y_buffer  = (uint8_t*)ADD_OFFSET_OR_NULL(
            pcs_ref->altref_buffer_highbd[PLANE_Y],
            pic_ptr_ref->border + (pic_ptr_ref->y_stride * pic_ptr_ref->border));
        reference_ptr.u_buffer = (uint8_t*)ADD_OFFSET_OR_NULL(
            pcs_ref->altref_buffer_highbd[PLANE_U],
            (pic_ptr_ref->border >> ss_x) + (pic_ptr_ref->u_stride * (pic_ptr_ref->border >> ss_x)));
        reference_ptr.v_buffer = (uint8_t*)ADD_OFFSET_OR_NULL(
            pcs_ref->altref_buffer_highbd[PLANE_V],
            (pic_ptr_ref->border >> ss_x) + (pic_ptr_ref->v_stride * (pic_ptr_ref->border >> ss_x)));
        reference_ptr.border           = pic_ptr_ref->border;
        reference_ptr.y_stride         = pic_ptr_ref->y_stride;
        reference_ptr.u_stride         = pic_ptr_ref->u_stride;
        reference_ptr.v_stride         = pic_ptr_ref->v_stride;
        reference_ptr.width            = pic_ptr_ref->width;
        reference_ptr.height           = pic_ptr_ref->height;
        reference_ptr.y_buffer_bit_inc = NULL;
        reference_ptr.u_buffer_bit_inc = NULL;
        reference_ptr.v_buffer_bit_inc = NULL;
    }

    uint16_t local_origin_x = 0;
    uint16_t local_origin_y = 0;
    uint16_t pu_origin_x    = sb_origin_x + local_origin_x;
    uint16_t pu_origin_y    = sb_origin_y + local_origin_y;
    int32_t  mirow          = pu_origin_y >> MI_SIZE_LOG2;
    int32_t  micol          = pu_origin_x >> MI_SIZE_LOG2;

    blk_ptr.av1xd->mb_to_top_edge    = -(int32_t)((mirow * MI_SIZE) * 8);
    blk_ptr.av1xd->mb_to_bottom_edge = ((pcs->av1_cm->mi_rows - mi_size_high[BLOCK_64X64] - mirow) * MI_SIZE) * 8;
    blk_ptr.av1xd->mb_to_left_edge   = -(int32_t)((micol * MI_SIZE) * 8);
    blk_ptr.av1xd->mb_to_right_edge  = ((pcs->av1_cm->mi_cols - mi_size_wide[BLOCK_64X64] - micol) * MI_SIZE) * 8;

    // Perform final pass using the 1/8 MV
    // AV1 MVs are always in 1/8th pel precision.
    BlockModeInfo block_mi = {.mv[0]              = {{me_ctx->tf_64x64_mv_x, me_ctx->tf_64x64_mv_y}},
                              .ref_frame[0]       = LAST_FRAME,
                              .ref_frame[1]       = NONE_FRAME,
                              .is_interintra_used = 0,
                              .motion_mode        = SIMPLE_TRANSLATION,
                              .interp_filters     = (uint32_t)interp_filters,
                              .mode               = NEWMV,
                              .use_intrabc        = 0};
    svt_aom_inter_prediction(scs,
                             NULL, //pcs,
                             &block_mi,
                             NULL, // wm_params
                             NULL, // wm_params
                             &blk_ptr,
                             BLOCK_64X64,
                             PART_N,
                             false, // use_precomputed_obmc
                             false, // use_precomputed_ii
                             NULL, // ctx
                             NULL,
                             NULL,
                             NULL,
                             !is_highbd ? pic_ptr_ref : &reference_ptr,
                             NULL, //ref_pic_list1,
                             pu_origin_x,
                             pu_origin_y,
                             &prediction_ptr,
                             local_origin_x,
                             local_origin_y,
                             me_ctx->tf_chroma ? PICTURE_BUFFER_DESC_FULL_MASK : PICTURE_BUFFER_DESC_LUMA_MASK,
                             (uint8_t)encoder_bit_depth,
                             is_highbd);
}

static void tf_32x32_inter_prediction(PictureParentControlSet* pcs, MeContext* me_ctx, PictureParentControlSet* pcs_ref,
                                      EbPictureBufferDesc* pic_ptr_ref, EbByte* pred, uint16_t** pred_16bit,
                                      uint32_t sb_origin_x, uint32_t sb_origin_y, uint32_t ss_x,
                                      int encoder_bit_depth) {
    SequenceControlSet* scs            = pcs->scs;
    const InterpFilters interp_filters = av1_make_interp_filters(MULTITAP_SHARP, MULTITAP_SHARP);

    bool is_highbd = (SVT_EFFECTIVE_BIT_DEPTH(encoder_bit_depth) == 8) ? (uint8_t)false : (uint8_t)true;

    BlkStruct   blk_ptr;
    MacroBlockD av1xd;
    blk_ptr.av1xd = &av1xd;

    EbPictureBufferDesc reference_ptr;
    EbPictureBufferDesc prediction_ptr;

    prediction_ptr.border   = 0;
    prediction_ptr.y_stride = TF_BW;
    prediction_ptr.u_stride = (uint16_t)TF_BW >> ss_x;
    prediction_ptr.v_stride = (uint16_t)TF_BW >> ss_x;

    if (!is_highbd) {
        prediction_ptr.y_buffer = pred[PLANE_Y];
        prediction_ptr.u_buffer = pred[PLANE_U];
        prediction_ptr.v_buffer = pred[PLANE_V];
    } else {
        prediction_ptr.y_buffer = (uint8_t*)pred_16bit[PLANE_Y];
        prediction_ptr.u_buffer = (uint8_t*)pred_16bit[PLANE_U];
        prediction_ptr.v_buffer = (uint8_t*)pred_16bit[PLANE_V];
        reference_ptr.y_buffer  = (uint8_t*)ADD_OFFSET_OR_NULL(
            pcs_ref->altref_buffer_highbd[PLANE_Y],
            pic_ptr_ref->border + (pic_ptr_ref->y_stride * pic_ptr_ref->border));
        reference_ptr.u_buffer = (uint8_t*)ADD_OFFSET_OR_NULL(
            pcs_ref->altref_buffer_highbd[PLANE_U],
            (pic_ptr_ref->border >> ss_x) + (pic_ptr_ref->u_stride * (pic_ptr_ref->border >> ss_x)));
        reference_ptr.v_buffer = (uint8_t*)ADD_OFFSET_OR_NULL(
            pcs_ref->altref_buffer_highbd[PLANE_V],
            (pic_ptr_ref->border >> ss_x) + (pic_ptr_ref->v_stride * (pic_ptr_ref->border >> ss_x)));
        reference_ptr.border           = pic_ptr_ref->border;
        reference_ptr.y_stride         = pic_ptr_ref->y_stride;
        reference_ptr.u_stride         = pic_ptr_ref->u_stride;
        reference_ptr.v_stride         = pic_ptr_ref->v_stride;
        reference_ptr.width            = pic_ptr_ref->width;
        reference_ptr.height           = pic_ptr_ref->height;
        reference_ptr.y_buffer_bit_inc = NULL;
        reference_ptr.u_buffer_bit_inc = NULL;
        reference_ptr.v_buffer_bit_inc = NULL;
    }

    uint32_t idx_32x32 = me_ctx->idx_32x32;
    if (me_ctx->tf_32x32_block_split_flag[idx_32x32]) {
        for (uint32_t idx_16x16 = 0; idx_16x16 < 4; idx_16x16++) {
            if (me_ctx->tf_16x16_block_split_flag[idx_32x32][idx_16x16]) {
                uint32_t bsize = 8;

                for (uint32_t idx_8x8 = 0; idx_8x8 < 4; idx_8x8++) {
                    uint32_t pu_index = idx_32x32_to_idx_8x8[idx_32x32][idx_16x16][idx_8x8];

                    uint32_t idx_y          = subblock_xy_8x8[pu_index][0];
                    uint32_t idx_x          = subblock_xy_8x8[pu_index][1];
                    uint16_t local_origin_x = idx_x * bsize;
                    uint16_t local_origin_y = idx_y * bsize;
                    uint16_t pu_origin_x    = sb_origin_x + local_origin_x;
                    uint16_t pu_origin_y    = sb_origin_y + local_origin_y;
                    int32_t  mirow          = pu_origin_y >> MI_SIZE_LOG2;
                    int32_t  micol          = pu_origin_x >> MI_SIZE_LOG2;

                    blk_ptr.av1xd->mb_to_top_edge    = -(int32_t)((mirow * MI_SIZE) * 8);
                    blk_ptr.av1xd->mb_to_bottom_edge = ((pcs->av1_cm->mi_rows - mi_size_high[BLOCK_8X8] - mirow) *
                                                        MI_SIZE) *
                        8;
                    blk_ptr.av1xd->mb_to_left_edge  = -(int32_t)((micol * MI_SIZE) * 8);
                    blk_ptr.av1xd->mb_to_right_edge = ((pcs->av1_cm->mi_cols - mi_size_wide[BLOCK_8X8] - micol) *
                                                       MI_SIZE) *
                        8;
                    // Perform final pass using the 1/8 MV
                    //AV1 MVs are always in 1/8th pel precision.
                    BlockModeInfo block_mi = {
                        .mv[0]              = {{me_ctx->tf_8x8_mv_x[idx_32x32 * 16 + 4 * idx_16x16 + idx_8x8],
                                                me_ctx->tf_8x8_mv_y[idx_32x32 * 16 + 4 * idx_16x16 + idx_8x8]}},
                        .ref_frame[0]       = LAST_FRAME,
                        .ref_frame[1]       = NONE_FRAME,
                        .is_interintra_used = 0,
                        .motion_mode        = SIMPLE_TRANSLATION,
                        .interp_filters     = (uint32_t)interp_filters,
                        .mode               = NEWMV,
                        .use_intrabc        = 0};
                    svt_aom_inter_prediction(
                        scs,
                        NULL, //pcs,
                        &block_mi,
                        NULL, // wm_params
                        NULL, // wm_params
                        &blk_ptr,
                        BLOCK_8X8,
                        PART_N,
                        false, // use_precomputed_obmc
                        false, // use_precomputed_ii
                        NULL, // ctx
                        NULL,
                        NULL,
                        NULL,
                        !is_highbd ? pic_ptr_ref : &reference_ptr,
                        NULL, //ref_pic_list1,
                        pu_origin_x,
                        pu_origin_y,
                        &prediction_ptr,
                        local_origin_x,
                        local_origin_y,
                        me_ctx->tf_chroma ? PICTURE_BUFFER_DESC_FULL_MASK : PICTURE_BUFFER_DESC_LUMA_MASK,
                        (uint8_t)encoder_bit_depth,
                        is_highbd);
                }
            } else {
                uint32_t bsize    = 16;
                uint32_t pu_index = idx_32x32_to_idx_16x16[idx_32x32][idx_16x16];

                uint32_t idx_y          = subblock_xy_16x16[pu_index][0];
                uint32_t idx_x          = subblock_xy_16x16[pu_index][1];
                uint16_t local_origin_x = idx_x * bsize;
                uint16_t local_origin_y = idx_y * bsize;
                uint16_t pu_origin_x    = sb_origin_x + local_origin_x;
                uint16_t pu_origin_y    = sb_origin_y + local_origin_y;
                int32_t  mirow          = pu_origin_y >> MI_SIZE_LOG2;
                int32_t  micol          = pu_origin_x >> MI_SIZE_LOG2;

                blk_ptr.av1xd->mb_to_top_edge    = -(int32_t)((mirow * MI_SIZE) * 8);
                blk_ptr.av1xd->mb_to_bottom_edge = ((pcs->av1_cm->mi_rows - mi_size_high[BLOCK_16X16] - mirow) *
                                                    MI_SIZE) *
                    8;
                blk_ptr.av1xd->mb_to_left_edge  = -(int32_t)((micol * MI_SIZE) * 8);
                blk_ptr.av1xd->mb_to_right_edge = ((pcs->av1_cm->mi_cols - mi_size_wide[BLOCK_16X16] - micol) *
                                                   MI_SIZE) *
                    8;
                // Perform final pass using the 1/8 MV
                //AV1 MVs are always in 1/8th pel precision.
                BlockModeInfo block_mi = {.mv[0]              = {{me_ctx->tf_16x16_mv_x[idx_32x32 * 4 + idx_16x16],
                                                                  me_ctx->tf_16x16_mv_y[idx_32x32 * 4 + idx_16x16]}},
                                          .ref_frame[0]       = LAST_FRAME,
                                          .ref_frame[1]       = NONE_FRAME,
                                          .is_interintra_used = 0,
                                          .motion_mode        = SIMPLE_TRANSLATION,
                                          .interp_filters     = (uint32_t)interp_filters,
                                          .mode               = NEWMV,
                                          .use_intrabc        = 0};
                svt_aom_inter_prediction(
                    scs,
                    NULL, //pcs,
                    &block_mi,
                    NULL, // wm_params
                    NULL, // wm_params
                    &blk_ptr,
                    BLOCK_16X16,
                    PART_N,
                    false, // use_precomputed_obmc
                    false, // use_precomputed_ii
                    NULL, // ctx
                    NULL,
                    NULL,
                    NULL,
                    !is_highbd ? pic_ptr_ref : &reference_ptr,
                    NULL, //ref_pic_list1,
                    pu_origin_x,
                    pu_origin_y,
                    &prediction_ptr,
                    local_origin_x,
                    local_origin_y,
                    me_ctx->tf_chroma ? PICTURE_BUFFER_DESC_FULL_MASK : PICTURE_BUFFER_DESC_LUMA_MASK,
                    (uint8_t)encoder_bit_depth,
                    is_highbd);
            }
        }
    } else {
        uint32_t bsize = 32;

        uint32_t idx_x = idx_32x32 & 0x1;
        uint32_t idx_y = idx_32x32 >> 1;

        uint16_t local_origin_x = idx_x * bsize;
        uint16_t local_origin_y = idx_y * bsize;
        uint16_t pu_origin_x    = sb_origin_x + local_origin_x;
        uint16_t pu_origin_y    = sb_origin_y + local_origin_y;
        int32_t  mirow          = pu_origin_y >> MI_SIZE_LOG2;
        int32_t  micol          = pu_origin_x >> MI_SIZE_LOG2;

        blk_ptr.av1xd->mb_to_top_edge    = -(int32_t)((mirow * MI_SIZE) * 8);
        blk_ptr.av1xd->mb_to_bottom_edge = ((pcs->av1_cm->mi_rows - mi_size_high[BLOCK_32X32] - mirow) * MI_SIZE) * 8;
        blk_ptr.av1xd->mb_to_left_edge   = -(int32_t)((micol * MI_SIZE) * 8);
        blk_ptr.av1xd->mb_to_right_edge  = ((pcs->av1_cm->mi_cols - mi_size_wide[BLOCK_32X32] - micol) * MI_SIZE) * 8;

        // Perform final pass using the 1/8 MV
        //AV1 MVs are always in 1/8th pel precision.
        BlockModeInfo block_mi = {.mv[0] = {{me_ctx->tf_32x32_mv_x[idx_32x32], me_ctx->tf_32x32_mv_y[idx_32x32]}},
                                  .ref_frame[0]       = LAST_FRAME,
                                  .ref_frame[1]       = NONE_FRAME,
                                  .is_interintra_used = 0,
                                  .motion_mode        = SIMPLE_TRANSLATION,
                                  .interp_filters     = (uint32_t)interp_filters,
                                  .mode               = NEWMV,
                                  .use_intrabc        = 0};
        svt_aom_inter_prediction(scs,
                                 NULL, //pcs,
                                 &block_mi,
                                 NULL, // wm_params
                                 NULL, // wm_params
                                 &blk_ptr,
                                 BLOCK_32X32,
                                 PART_N,
                                 false, // use_precomputed_obmc
                                 false, // use_precomputed_ii
                                 NULL, // ctx
                                 NULL,
                                 NULL,
                                 NULL,
                                 !is_highbd ? pic_ptr_ref : &reference_ptr,
                                 NULL, //ref_pic_list1,
                                 pu_origin_x,
                                 pu_origin_y,
                                 &prediction_ptr,
                                 local_origin_x,
                                 local_origin_y,
                                 me_ctx->tf_chroma ? PICTURE_BUFFER_DESC_FULL_MASK : PICTURE_BUFFER_DESC_LUMA_MASK,
                                 (uint8_t)encoder_bit_depth,
                                 is_highbd);
    }
}

static inline int tf_tapered_luma_q11(int bias, int scale, int limit) {
    const int mag        = abs(bias);
    const int threshold  = 3 * scale * (1 << 10);
    const int correction = AOMMIN(mag, AOMMAX(mag - threshold, 0) * 5 / 4);
    const int amount     = AOMMIN(correction, limit << 11);
    return bias < 0 ? -amount : amount;
}

static bool tf_refit_luma(const uint8_t* src, const uint16_t* src_hbd, int stride, const uint8_t* pred,
                          const uint16_t* pred_hbd, int bx, int by, int offset, int tolerance, int sums[4],
                          int* residual_energy) {
    int residual = 0;
    int total = 0;
    for (int q = 0; q < 4; ++q) {
        const int x   = bx + (q & 1) * 8;
        const int y   = by + (q >> 1) * 8;
        int       sum = 0, count = 0;
        for (int i = 0; i < 8; ++i) {
            const int k   = (y + i) * TF_BW + x;
            const int pos = (y + i) * stride + x;
            for (int j = 0; j < 8; ++j) {
                const int diff = src_hbd ? pred_hbd[k + j] - src_hbd[pos + j] : pred[k + j] - src[pos + j];
                const int keep = abs(diff - offset) <= tolerance;
                sum += keep * diff;
                count += keep;
                residual += keep * (diff - offset) * (diff - offset);
            }
        }
        if (count < 48) {
            return false;
        }
        total += count;
        sums[q] = (sum * 64 + (sum < 0 ? -count : count) / 2) / count;
    }
    *residual_energy = residual;
    return total >= 224;
}

typedef struct {
    int  mean, dx, dy;
    int  matches, peak, offset;
    bool refit;
} TfLumaFit;

static int tf_luma_limit(const uint8_t* src, const uint16_t* src_hbd, int stride, const uint8_t* pred,
                         const uint16_t* pred_hbd, int bx, int by, const TfLumaFit* fit, int scale) {
    const int base_limit = 24 * scale;
    const int max_limit  = 64 * scale;
    const int unit       = 16 * 16 * scale * scale;
    const int low        = 3 * 3 * unit;
    const int high       = 5 * 5 * unit;
    int       sse        = 0;
    for (int y = 0; y < 16; ++y) {
        const int row = fit->mean + (2 * y - 15) * fit->dy;
        const int k   = (by + y) * TF_BW + bx;
        const int pos = (by + y) * stride + bx;
        for (int x = 0; x < 16; ++x) {
            const int diff = src_hbd ? pred_hbd[k + x] - src_hbd[pos + x] : pred[k + x] - src[pos + x];
            const int bias = ROUND_POWER_OF_TWO_SIGNED(row + (2 * x - 15) * fit->dx, 11);
            const int err  = AOMMIN(abs(diff - bias), base_limit);
            sse += err * err;
        }
        if (sse >= high) {
            return base_limit;
        }
    }
    return base_limit + (max_limit - base_limit) * (high - AOMMAX(sse, low)) / (high - low);
}

static void tf_match_luma(const uint8_t* src, const uint16_t* src_hbd, int stride, uint8_t* pred, uint16_t* pred_hbd,
                          TfChromaGrid* saved, bool keyframe) {
    const int scale = src_hbd ? 4 : 1;

    const int tolerance = 12 * scale;
    int       grid[10][10];
    bool      missing         = false;
    int       fitted          = 0;
    uint64_t  cell_energy = 0;
    uint64_t  residual_energy = 0;
    bool      refitted        = false;
    TfLumaFit fits[TF_BH / 16][TF_BW / 16];
    int       signal = 0;
    uint64_t  energy = 0;
    for (int by = 0; by < TF_BH; by += 16) {
        for (int bx = 0; bx < TF_BW; bx += 16) {
            int sums[4] = {0};
            int matches = 0;
            int peak    = 0;
            int sse     = 0;
            for (int q = 0; q < 4; ++q) {
                const int x = bx + (q & 1) * 8;
                const int y = by + (q >> 1) * 8;
                for (int i = 0; i < 8; ++i) {
                    const int k   = (y + i) * TF_BW + x;
                    const int pos = (y + i) * stride + x;
                    for (int j = 0; j < 8; ++j) {
                        const int diff = src_hbd ? pred_hbd[k + j] - src_hbd[pos + j] : pred[k + j] - src[pos + j];
                        sums[q] += diff;
                        matches += diff == 0;
                        peak = AOMMAX(peak, abs(diff));
                        sse += diff * diff;
                    }
                }
            }

            energy += sse;
            for (int q = 0; q < 4; ++q) {
                cell_energy += (int64_t)sums[q] * sums[q];
            }
            TfLumaFit* fit = &fits[by / 16][bx / 16];
            const int  total = sums[0] + sums[1] + sums[2] + sums[3];
            fit->offset      = ROUND_POWER_OF_TWO_SIGNED(total, 8);
            fit->refit     = matches < 128 && peak > tolerance + abs(fit->offset);
            int residual;
            if (fit->refit &&
                !tf_refit_luma(src, src_hbd, stride, pred, pred_hbd, bx, by, fit->offset, tolerance, sums, &residual)) {
                missing = true;
                *fit = (TfLumaFit){0};
                continue;
            }
            refitted |= fit->refit;
            if (!fit->refit) {
                residual = sse - fit->offset * (2 * total - 256 * fit->offset);
            }
            residual_energy += residual;
            fit->mean    = 8 * (sums[0] + sums[1] + sums[2] + sums[3]);
            fit->dx      = sums[1] + sums[3] - sums[0] - sums[2];
            fit->dy      = sums[2] + sums[3] - sums[0] - sums[1];
            for (int q = 0; q < 4; ++q) {
                grid[1 + by / 8 + q / 2][1 + bx / 8 + q % 2] = sums[q];
            }
            fit->matches = matches;
            fit->peak    = peak;
            fitted += matches < 128;
            signal += abs(fit->mean) / 8;
        }
    }

    const bool coherent = (uint64_t)signal * signal > energy * (BLK_PELS / 4);
    const int  unit     = BLK_PELS * scale;
    const int  regions     = BLK_PELS / (16 * 16);
    const bool supported   = fitted == regions;
    const bool partial     = keyframe && missing && fitted >= regions / 2;
    const int  samples     = partial ? fitted * 256 * scale * scale : unit * scale;
    const int  cutoff      = (partial ? 12 : 9) * samples;
    const int  confidence  = refitted && signal > unit / 2 && residual_energy < (uint64_t)cutoff
          ? AOMMIN(256, (cutoff - (int)residual_energy) * 256 / (cutoff - 4 * samples))
          : 0;
    int        blend      = coherent ? CLIP3(0, 256, (signal - 3 * unit / 2) * 128 / unit) : 0;
    bool interpolate = (blend || confidence) && supported && 64 * energy > cell_energy + 64 * BLK_PELS * scale * scale;
    if (interpolate) {
        int jump = 0;
        for (int y = 1; y <= 8; ++y) {
            for (int x = 1; x < 8; ++x) {
                jump = AOMMAX(jump, abs(grid[y][x + 1] - grid[y][x]));
                jump = AOMMAX(jump, abs(grid[x + 1][y] - grid[x][y]));
            }
        }
        interpolate = jump <= 64 * tolerance;
    }
    int attenuation = 0;
    if ((interpolate || partial) && confidence) {
        const int target = CLIP3(0, 256, (signal - unit / 2) * 256 / unit);
        blend += ((target - blend) * confidence + 128) >> 8;
        attenuation = interpolate ? (confidence * target + 128) >> 8 : 0;
    }
    if (interpolate) {
        for (int y = 1; y <= 8; y++) {
            grid[y][0] = 2 * grid[y][1] - grid[y][2];
            grid[y][9] = 2 * grid[y][8] - grid[y][7];
        }
        for (int x = 0; x <= 9; x++) {
            grid[0][x] = 2 * grid[1][x] - grid[2][x];
            grid[9][x] = 2 * grid[8][x] - grid[7][x];
        }
        if (saved && (blend == 256 || attenuation)) {
            saved->state = TF_CHROMA_MATCH;
            for (int y = 0; y < 8; y++) {
                for (int x = 0; x < 8; x++) {
                    saved->bias[8 * y + x] = ROUND_POWER_OF_TWO_SIGNED(grid[y + 1][x + 1] * blend, 10);
                }
            }
        }
    }
    for (int by = 0; by < TF_BH; by += 16) {
        for (int bx = 0; bx < TF_BW; bx += 16) {
            const TfLumaFit* fit    = &fits[by / 16][bx / 16];
            const int        mean   = fit->mean;
            const int        dx     = fit->dx;
            const int        dy     = fit->dy;
            const int        span   = 15 * abs(dx);
            const bool       sparse = fit->matches >= 128 ||
                (coherent && fit->matches >= 16 && abs(mean) >= 3 * scale * 1024 &&
                 fit->peak <= 2 * (abs(mean) >> 11));
            if (sparse && saved) {
                saved->state = TF_CHROMA_SKIP;
            }
            const int weight = sparse ? 0 : blend;
            const int bound  = abs(mean) + span + 15 * abs(dy);
            int       limit  = 24 * scale;
            if (!sparse && bound > (limit << 11)) {
                limit = tf_luma_limit(src, src_hbd, stride, pred, pred_hbd, bx, by, fit, scale);
            }
            if (weight ? bound < 1024 : tf_tapered_luma_q11(bound, scale, limit) < 1024) {
                continue;
            }
            for (int y = 0; y < 16; ++y) {
                const int row = mean + (2 * y - 15) * dy;
                if (!weight && !sparse && tf_tapered_luma_q11(abs(row) + span, scale, limit) < 1024) {
                    continue;
                }
                int col[4];
                if (weight && interpolate) {
                    const int gy = (by + y + 4) >> 3;
                    const int wy = (2 * y + 9) & 15;
                    for (int j = 0; j < 4; j++) {
                        col[j] = (16 - wy) * grid[gy][bx / 8 + j] + wy * grid[gy + 1][bx / 8 + j];
                    }
                }
                for (int x = 0; x < 16; ++x) {
                    const int k      = (by + y) * TF_BW + bx + x;
                    const int pos    = (by + y) * stride + bx + x;
                    const int center = src_hbd ? src_hbd[pos] : src[pos];
                    const int sample = src_hbd ? pred_hbd[k] : pred[k];
                    int       bias   = row + (2 * x - 15) * dx;
                    if (weight && interpolate) {
                        const int taper = AOMMAX(abs(2 * x - 15), abs(2 * y - 15)) - 7;
                        if (taper > 0) {
                            const int gx      = (x + 4) >> 3;
                            const int wx      = (2 * x + 9) & 15;
                            const int interp  = ROUND_POWER_OF_TWO_SIGNED((16 - wx) * col[gx] + wx * col[gx + 1], 3);
                            const int diff    = interp - bias;
                            const int support = CLIP3(0, 8, 16 - (abs(diff) >> (src_hbd ? 10 : 8)));
                            bias += diff * taper * support / 64;
                        }
                    }
                    const int offset = ROUND_POWER_OF_TWO_SIGNED(bias, 11);
                    int       adjusted;
                    if ((fit->refit && abs(sample - center - fit->offset) > tolerance) ||
                        (limit > 24 * scale && abs(sample - center - offset) > tolerance)) {
                        adjusted = center;
                    } else if (weight == 256) {
                        const int delta = CLIP3(-limit, limit, offset);
                        adjusted        = CLIP3(0, src_hbd ? 1023 : 255, sample - delta);
                    } else {
                        const int diff  = (sample - center) * (1 << 11);
                        const int taper = tf_tapered_luma_q11(sparse ? diff : bias, scale, limit);
                        const int safe  = CLIP3(AOMMIN(0, diff), AOMMAX(0, diff), taper);
                        int       delta;
                        if (weight) {
                            const int full = CLIP3(-(limit << 11), limit << 11, bias);
                            delta = ROUND_POWER_OF_TWO_SIGNED((256 - weight) * safe + weight * full, 19);
                        } else {
                            delta = ROUND_POWER_OF_TWO_SIGNED(safe, 11);
                        }
                        adjusted = CLIP3(0, src_hbd ? 1023 : 255, sample - delta);
                    }
                    if (attenuation && !sparse) {
                        const int d = adjusted - center;
                        if (abs(d) > 3 * scale) {
                            const int excess = AOMMIN(4 * scale, abs(d) - 3 * scale);
                            adjusted -= ROUND_POWER_OF_TWO_SIGNED(d * attenuation * excess, src_hbd ? 12 : 10);
                        }
                    }
                    if (src_hbd) {
                        pred_hbd[k] = (uint16_t)adjusted;
                    } else {
                        pred[k] = (uint8_t)adjusted;
                    }
                }
            }
        }
    }
}

void svt_aom_tf_match_luma(const uint8_t* src, const uint16_t* src_hbd, int stride, uint8_t* pred, uint16_t* pred_hbd) {
    tf_match_luma(src, src_hbd, stride, pred, pred_hbd, NULL, false);
}

void svt_aom_tf_match_chroma(const uint8_t* src, const uint16_t* src_hbd, int stride, uint8_t* pred, uint16_t* pred_hbd,
                             int subsampling, TfChromaGrid* saved) {
    assert(subsampling == 0 || subsampling == 1);
    const int log_side  = 3 - subsampling;
    const int side      = 1 << log_side;
    const int width     = TF_BW >> subsampling;
    const int scale     = src_hbd ? 4 : 1;
    const int tolerance = 12 * scale;
    const int unit      = width * width * scale;

    enum { cells = TF_BW / 8 };

    int      grid[cells + 2][cells + 2];
    int      signal = 0, peak = 0, jump = 0;
    uint64_t energy = 0;
    for (int by = 1; by <= cells; ++by) {
        for (int bx = 1; bx <= cells; ++bx) {
            int sum = 0, sse = 0;
            for (int i = 0; i < side; ++i) {
                const int y   = (by - 1) * side + i;
                const int pos = y * stride + (bx - 1) * side;
                const int k   = y * width + (bx - 1) * side;
                for (int j = 0; j < side; ++j) {
                    const int diff = src_hbd ? pred_hbd[k + j] - src_hbd[pos + j] : pred[k + j] - src[pos + j];
                    sum += diff;
                    sse += diff * diff;
                }
            }
            signal += abs(sum);
            energy += sse;
            peak = AOMMAX(peak, abs(sum));
            if (bx > 1) {
                jump = AOMMAX(jump, abs(sum - grid[by][bx - 1]));
            }
            if (by > 1) {
                jump = AOMMAX(jump, abs(sum - grid[by - 1][bx]));
            }
            grid[by][bx] = sum;
        }
    }

    const int  cell_limit = tolerance * side * side;
    const bool smooth     = signal > unit && (uint64_t)signal * signal > energy * (width * width / 4) &&
        jump <= 2 * cell_limit;
    if (saved) {
        saved->state = smooth ? TF_CHROMA_MATCH : (peak <= cell_limit ? TF_CHROMA_NEUTRAL : TF_CHROMA_SKIP);
    }
    if (!smooth && peak <= cell_limit) {
        return;
    }
    const int weight = smooth ? AOMMIN(256, (signal - unit) * 128 / unit) : 0;

    for (int y = 1; y <= cells; ++y) {
        for (int x = 1; x <= cells; ++x) {
            grid[y][x] = ROUND_POWER_OF_TWO_SIGNED(grid[y][x] * weight, 2 * log_side);
        }
        if (saved && smooth) {
            for (int x = 1; x <= cells; ++x) {
                saved->bias[(y - 1) * cells + x - 1] = (int16_t)ROUND_POWER_OF_TWO_SIGNED(grid[y][x], 4);
            }
        }
        grid[y][0]         = 2 * grid[y][1] - grid[y][2];
        grid[y][cells + 1] = 2 * grid[y][cells] - grid[y][cells - 1];
    }
    for (int x = 0; x <= cells + 1; ++x) {
        grid[0][x]         = 2 * grid[1][x] - grid[2][x];
        grid[cells + 1][x] = 2 * grid[cells][x] - grid[cells - 1][x];
    }

    for (int y = 0; y < width; ++y) {
        const int gy = (y + side / 2) >> log_side;
        const int wy = (2 * y + side + 1) & (2 * side - 1);
        int       row[cells + 2];
        for (int x = 0; x <= cells + 1; ++x) {
            row[x] = (2 * side - wy) * grid[gy][x] + wy * grid[gy + 1][x];
        }
        for (int x = 0; x < width; ++x) {
            const int gx       = (x + side / 2) >> log_side;
            const int wx       = (2 * x + side + 1) & (2 * side - 1);
            const int bias     = (2 * side - wx) * row[gx] + wx * row[gx + 1];
            const int offset   = ROUND_POWER_OF_TWO_SIGNED(bias, 8 + 2 * (log_side + 1));
            const int pos      = y * stride + x;
            const int k        = y * width + x;
            const int center   = src_hbd ? src_hbd[pos] : src[pos];
            const int sample   = src_hbd ? pred_hbd[k] : pred[k];
            int       adjusted = sample - CLIP3(-64 * scale, 64 * scale, offset);
            if (sample == center || abs(adjusted - center) > tolerance) {
                adjusted = center;
            }
            if (src_hbd) {
                pred_hbd[k] = (uint16_t)CLIP3(0, 1023, adjusted);
            } else {
                pred[k] = (uint8_t)CLIP3(0, 255, adjusted);
            }
        }
    }
}

static void tf_save_weights(TfChromaGrid* ref, TfChromaGrid* total, const uint16_t* count, int width) {
    for (int i = 0; i < 16; ++i) {
        const int pos    = ((i / 4) * width + i % 4) * (width / 4);
        const int weight = count[pos];
        ref->weight[i]   = weight - total->weight[i];
        total->weight[i] = weight;
    }
}

static void tf_blend_edge(const TfChromaGrid* a, const TfChromaGrid* b, int refs, int center, uint8_t* dst,
                          uint16_t* dst_hbd, int stride, int subsampling, bool vertical, bool luma) {
    const int side        = 8 >> subsampling;
    const int across      = vertical ? 1 : stride;
    const int along       = vertical ? stride : 1;
    const int scale       = dst_hbd ? 4 : 1;
    const int limit       = 12 * scale * 16;
    const int cap         = 4 * scale * 16;
    int       delta[2][8] = {{0}};
    bool      active      = false;

    for (int r = 0; r < refs; ++r) {
        if (a[r].state == TF_CHROMA_SKIP || b[r].state == TF_CHROMA_SKIP ||
            (a[r].state != TF_CHROMA_MATCH && b[r].state != TF_CHROMA_MATCH)) {
            continue;
        }
        active = true;
        for (int i = 0; i < 8; ++i) {
            const int j   = vertical ? i * 8 : i;
            const int inc = vertical ? 1 : 8;
            const int k   = vertical ? (i / 2) * 4 : i / 2;
            const int end = vertical ? 3 : 12;
            const int a0  = a[r].bias[j + 7 * inc];
            const int b0  = b[r].bias[j];
            const int da  = 2 * a0 - a[r].bias[j + 6 * inc] - b0;
            const int db  = 2 * b0 - b[r].bias[j + inc] - a0;
            if (abs(a0 - b0) > limit || abs(da) > limit || abs(db) > limit) {
                continue;
            }
            if (luma) {
                if (abs(da) > 2 * scale * 16 || abs(db) > 2 * scale * 16) {
                    continue;
                }
                const int shift = (da - db) / 2;
                delta[0][i] += shift * a[r].weight[k + end];
                delta[1][i] -= shift * b[r].weight[k];
                continue;
            }
            delta[0][i] += CLIP3(-cap, cap, da) * a[r].weight[k + end];
            delta[1][i] += CLIP3(-cap, cap, db) * b[r].weight[k];
        }
    }
    if (!active) {
        return;
    }

    for (int half = 0; half < 2; ++half) {
        const TfChromaGrid* total = half ? b + center : a + center;
        int*                d     = delta[half];
        for (int i = 0; i < 8; ++i) {
            const int edge = half ? 0 : 3;
            const int k    = vertical ? (i / 2) * 4 + edge : edge * 4 + i / 2;
            d[i] /= total->weight[k];
        }
    }

    for (int i = 0; i < 8 * side; ++i) {
        const int p    = i * along;
        const int jump = dst_hbd ? dst_hbd[p] - dst_hbd[p - across] : dst[p] - dst[p - across];
        if (abs(jump) > 12 * scale) {
            continue;
        }
        const int cell = (i + side / 2) / side;
        const int frac = (2 * i + side + 1) & (2 * side - 1);
        for (int half = 0; half < 2; ++half) {
            const int* d    = delta[half];
            const int  diff = (2 * side - frac) * d[MAX(0, cell - 1)] + frac * d[MIN(7, cell)];
            for (int j = 0; j < side / 2; ++j) {
                const int add = ROUND_POWER_OF_TWO_SIGNED(diff * (side - 1 - 2 * j), 12 - 2 * subsampling);
                const int pos = i * along + (half ? j : -1 - j) * across;
                if (dst_hbd) {
                    dst_hbd[pos] = (uint16_t)CLIP3(0, 1023, dst_hbd[pos] + add);
                } else {
                    dst[pos] = (uint8_t)CLIP3(0, 255, dst[pos] + add);
                }
            }
        }
    }
}

void svt_aom_tf_blend_chroma_edge(const TfChromaGrid* a, const TfChromaGrid* b, int refs, int center, uint8_t* dst,
                                  uint16_t* dst_hbd, int stride, int subsampling, bool vertical) {
    tf_blend_edge(a, b, refs, center, dst, dst_hbd, stride, subsampling, vertical, false);
}

static inline int tf_source_luma(const EbPictureBufferDesc* src, int x, int y, bool highbd) {
    const int sample = src->y_buffer[y * src->y_stride + x];
    return highbd ? 4 * sample + (src->y_buffer_bit_inc[y * src->y_stride_bit_inc + x] >> 6) : sample;
}

static void tf_match_key_edges(const EbPictureBufferDesc* src, EbPictureBufferDesc* pic, uint16_t* hbd, bool vertical) {
    const int stride = pic->y_stride;
    const int across = vertical ? 1 : stride;
    const int along  = vertical ? stride : 1;
    const int width  = AOMMIN(pic->width, src->width);
    const int height = AOMMIN(pic->height, src->height);
    const int scale  = hbd ? 4 : 1;
    for (int edge = 16; edge + 4 <= (vertical ? width : height); edge += 16) {
        for (int start = 0; start + 8 <= (vertical ? height : width); start += 8) {
            const int base = edge * across + start * along;
            int       step = 0, change = 0, count = 0;
            unsigned  mask = 0;
            for (int i = 0; i < 8; i++) {
                const int p = base + i * along;
                int       a[4], b[4];
                for (int j = 0; j < 4; j++) {
                    a[j] = hbd ? hbd[p - (1 + j) * across] : pic->y_buffer[p - (1 + j) * across];
                    b[j] = hbd ? hbd[p + j * across] : pic->y_buffer[p + j * across];
                }
                const int gap = b[0] - a[0];
                if (abs(gap) > 6 * scale) {
                    continue;
                }
                const int x  = vertical ? edge : start + i;
                const int y  = vertical ? start + i : edge;
                const int dx = vertical, dy = !vertical;
                const int orig = tf_source_luma(src, x, y, hbd != NULL) -
                    tf_source_luma(src, x - dx, y - dy, hbd != NULL);
                if (abs(orig) > 6 * scale || abs(gap - orig) > 6 * scale) {
                    continue;
                }
                mask |= 1u << i;
                int slope = 0;
                for (int j = 1; j < 4; j++) {
                    slope = AOMMAX(slope, abs(a[j] - a[j - 1]));
                    slope = AOMMAX(slope, abs(b[j] - b[j - 1]));
                }
                if (slope > 2 * scale) {
                    continue;
                }
                const int outer = tf_source_luma(src, x + dx, y + dy, hbd != NULL) -
                    tf_source_luma(src, x - 2 * dx, y - 2 * dy, hbd != NULL);
                step += 4 * gap + b[1] - a[1] - b[3] + a[3];
                change += gap - orig + CLIP3(-6 * scale, 6 * scale, b[1] - a[1] - outer);
                ++count;
            }
            if (count < 5 || step * change <= 0) {
                continue;
            }
            const int limit = 4 * AOMMIN(3 * scale * count, abs(change));
            const int delta = CLIP3(-limit, limit, step);
            for (int j = 0; j < 4; j++) {
                const int add = (abs(delta) * (7 - 2 * j) + 32 * count) / (64 * count);
                if (!add) {
                    break;
                }
                const int adjust = delta < 0 ? -add : add;
                for (int i = 0; i < 8; i++) {
                    if (!(mask & (1u << i))) {
                        continue;
                    }
                    const int p = base + i * along;
                    const int a = p - (j + 1) * across, b = p + j * across;
                    if (hbd) {
                        hbd[a] = CLIP3(0, 1023, hbd[a] + adjust);
                        hbd[b] = CLIP3(0, 1023, hbd[b] - adjust);
                    } else {
                        pic->y_buffer[a] = CLIP3(0, 255, pic->y_buffer[a] + adjust);
                        pic->y_buffer[b] = CLIP3(0, 255, pic->y_buffer[b] - adjust);
                    }
                }
            }
        }
    }
}

static void tf_finish_edges(PictureParentControlSet* pcs, EbPictureBufferDesc* pic, int ss, bool highbd, int planes) {
    const int cols   = (pic->width + TF_BW - 1) / TF_BW;
    const int rows   = (pic->height + TF_BH - 1) / TF_BH;
    const int center = pcs->past_altref_nframes;
    const int refs   = center + pcs->future_altref_nframes + 1;
    for (int plane = PLANE_Y; plane < planes; ++plane) {
        const int sub    = plane == PLANE_Y ? 0 : ss;
        const int width  = TF_BW >> sub;
        const int stride = pic->stride[plane];
        const int origin = (pic->border >> sub) * (stride + 1);
        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < cols; ++x) {
                const int           pos  = (y * stride + x) * width;
                uint8_t*            dst  = highbd ? NULL : pic->buffer[plane] + pos;
                uint16_t*           hbd  = highbd ? pcs->altref_buffer_highbd[plane] + origin + pos : NULL;
                const TfChromaGrid* tile = pcs->tf_chroma_grids + ((y * cols + x) * planes + plane) * refs;
                if (x) {
                    tf_blend_edge(
                        tile - planes * refs, tile, refs, center, dst, hbd, stride, sub, true, plane == PLANE_Y);
                }
                if (y) {
                    tf_blend_edge(tile - planes * cols * refs,
                                  tile,
                                  refs,
                                  center,
                                  dst,
                                  hbd,
                                  stride,
                                  sub,
                                  false,
                                  plane == PLANE_Y);
                }
            }
        }
    }
}

void svt_aom_get_final_filtered_pixels_c(MeContext* me_ctx, EbByte* src_center_ptr_start,
                                         uint16_t** altref_buffer_highbd_start, uint32_t** accum, uint16_t** count,
                                         const uint32_t* stride, int blk_y_src_offset, int blk_ch_src_offset,
                                         uint16_t blk_width_ch, uint16_t blk_height_ch, bool is_highbd) {
    int i, j, k;

    if (!is_highbd) {
        // Process luma
        int pos = blk_y_src_offset;
        for (i = 0, k = 0; i < TF_BH; i++) {
            for (j = 0; j < TF_BW; j++, k++) {
                assert(OD_DIVU(accum[PLANE_Y][k] + (count[PLANE_Y][k] >> 1), count[PLANE_Y][k]) < 256);
                src_center_ptr_start[PLANE_Y][pos] = (uint8_t)OD_DIVU(accum[PLANE_Y][k] + (count[PLANE_Y][k] >> 1),
                                                                      count[PLANE_Y][k]);
                pos++;
            }
            pos += stride[PLANE_Y] - TF_BW;
        }
        // Process chroma
        if (me_ctx->tf_chroma) {
            pos = blk_ch_src_offset;
            for (i = 0, k = 0; i < blk_height_ch; i++) {
                for (j = 0; j < blk_width_ch; j++, k++) {
                    assert(OD_DIVU(accum[PLANE_U][k] + (count[PLANE_U][k] >> 1), count[PLANE_U][k]) < 256);
                    src_center_ptr_start[PLANE_U][pos] = (uint8_t)OD_DIVU(accum[PLANE_U][k] + (count[PLANE_U][k] >> 1),
                                                                          count[PLANE_U][k]);
                    assert(OD_DIVU(accum[PLANE_U][k] + (count[PLANE_U][k] >> 1), count[PLANE_U][k]) < 256);
                    src_center_ptr_start[PLANE_V][pos] = (uint8_t)OD_DIVU(accum[PLANE_V][k] + (count[PLANE_V][k] >> 1),
                                                                          count[PLANE_V][k]);
                    pos++;
                }
                pos += stride[PLANE_U] - blk_width_ch;
            }
        }
    } else {
        // Process luma
        int pos = blk_y_src_offset;
        for (i = 0, k = 0; i < TF_BH; i++) {
            for (j = 0; j < TF_BW; j++, k++) {
                altref_buffer_highbd_start[PLANE_Y][pos] = (uint16_t)OD_DIVU(
                    accum[PLANE_Y][k] + (count[PLANE_Y][k] >> 1), count[PLANE_Y][k]);
                pos++;
            }
            pos += stride[PLANE_Y] - TF_BW;
        }
        // Process chroma
        if (me_ctx->tf_chroma) {
            pos = blk_ch_src_offset;
            for (i = 0, k = 0; i < blk_height_ch; i++) {
                for (j = 0; j < blk_width_ch; j++, k++) {
                    altref_buffer_highbd_start[PLANE_U][pos] = (uint16_t)OD_DIVU(
                        accum[PLANE_U][k] + (count[PLANE_U][k] >> 1), count[PLANE_U][k]);
                    altref_buffer_highbd_start[PLANE_V][pos] = (uint16_t)OD_DIVU(
                        accum[PLANE_V][k] + (count[PLANE_V][k] >> 1), count[PLANE_V][k]);
                    pos++;
                }
                pos += stride[PLANE_U] - blk_width_ch;
            }
        }
    }
}

/*
* Check whether to perform 64x64 pred only
*/
int8_t tf_use_64x64_pred(MeContext* me_ctx) {
    uint32_t dist_32x32 = 0;

    // 32x32
    for (unsigned i = 0; i < 4; i++) {
        dist_32x32 += me_ctx->p_best_sad_32x32[i];
    }

    int64_t dev_64x64_to_32x32 =
        (int64_t)(((int64_t)MAX(me_ctx->p_best_sad_64x64[0], 1) - (int64_t)MAX(dist_32x32, 1)) * 100) /
        (int64_t)MAX(dist_32x32, 1);
    if (dev_64x64_to_32x32 < me_ctx->tf_use_pred_64x64_only_th) {
        return 1;
    } else {
        return 0;
    }
}

static void convert_64x64_info_to_32x32_info(PictureParentControlSet* pcs, MeContext* ctx, EbByte* pred,
                                             uint16_t** pred_16bit, uint32_t* stride_pred, EbByte* src,
                                             uint16_t** src_16bit, uint32_t* stride_src, bool is_highbd) {
    ctx->tf_32x32_mv_x[0] = ctx->tf_64x64_mv_x;
    ctx->tf_32x32_mv_y[0] = ctx->tf_64x64_mv_y;

    ctx->tf_32x32_mv_x[1] = ctx->tf_64x64_mv_x;
    ctx->tf_32x32_mv_y[1] = ctx->tf_64x64_mv_y;

    ctx->tf_32x32_mv_x[2] = ctx->tf_64x64_mv_x;
    ctx->tf_32x32_mv_y[2] = ctx->tf_64x64_mv_y;

    ctx->tf_32x32_mv_x[3] = ctx->tf_64x64_mv_x;
    ctx->tf_32x32_mv_y[3] = ctx->tf_64x64_mv_y;

    ctx->tf_32x32_block_split_flag[0] = 0;
    ctx->tf_32x32_block_split_flag[1] = 0;
    ctx->tf_32x32_block_split_flag[2] = 0;
    ctx->tf_32x32_block_split_flag[3] = 0;
    memset(ctx->tf_16x16_block_split_flag, 0, sizeof(ctx->tf_16x16_block_split_flag[0][0]) * 4 * 4);

    // Update the 32x32 block-error
    for (int block_row = 0; block_row < 2; block_row++) {
        for (int block_col = 0; block_col < 2; block_col++) {
            uint32_t bsize = 32;
            uint64_t distortion;
            ctx->idx_32x32 = block_col + (block_row << 1);

            if (!is_highbd) {
                uint8_t* pred_y_ptr = pred[PLANE_Y] + bsize * block_row * stride_pred[PLANE_Y] + bsize * block_col;
                uint8_t* src_y_ptr  = src[PLANE_Y] + bsize * block_row * stride_src[PLANE_Y] + bsize * block_col;

                if (pcs->scs->static_config.enable_daala_filtering >= 2) {
                    const uint32_t qindex = pcs->frm_hdr.quantization_params.base_q_idx;
                    distortion = svt_spatial_full_distortion_daala_kernel(
                        src_y_ptr, 0, stride_src[PLANE_Y] << pcs->tf_ctrls.sub_sampling_shift,
                        pred_y_ptr, 0, stride_pred[PLANE_Y] << pcs->tf_ctrls.sub_sampling_shift,
                        bsize, bsize >> pcs->tf_ctrls.sub_sampling_shift,
                        EB_EIGHT_BIT, qindex, 1)
                        << pcs->tf_ctrls.sub_sampling_shift;
                } else {
                    const AomVarianceFnPtr* fn_ptr = pcs->tf_ctrls.sub_sampling_shift ? &svt_aom_mefn_ptr[BLOCK_32X16]
                                                                                      : &svt_aom_mefn_ptr[BLOCK_32X32];
                    unsigned int            sse;
                    distortion = fn_ptr->vf(pred_y_ptr,
                                            stride_pred[PLANE_Y] << pcs->tf_ctrls.sub_sampling_shift,
                                            src_y_ptr,
                                            stride_src[PLANE_Y] << pcs->tf_ctrls.sub_sampling_shift,
                                            &sse)
                        << pcs->tf_ctrls.sub_sampling_shift;
                }
            } else {
                uint16_t* pred_y_ptr = pred_16bit[PLANE_Y] + bsize * block_row * stride_pred[PLANE_Y] +
                    bsize * block_col;
                uint16_t* src_y_ptr = src_16bit[PLANE_Y] + bsize * block_row * stride_src[PLANE_Y] + bsize * block_col;

                if (pcs->scs->static_config.enable_daala_filtering >= 2) {
                    const uint32_t qindex = pcs->frm_hdr.quantization_params.base_q_idx;
                    distortion = svt_spatial_full_distortion_daala_kernel(
                        (uint8_t*)src_y_ptr, 0, stride_src[PLANE_Y] << pcs->tf_ctrls.sub_sampling_shift,
                        (uint8_t*)pred_y_ptr, 0, stride_pred[PLANE_Y] << pcs->tf_ctrls.sub_sampling_shift,
                        bsize, bsize >> pcs->tf_ctrls.sub_sampling_shift,
                        EB_TEN_BIT, qindex, 1)
                        << pcs->tf_ctrls.sub_sampling_shift;
                    distortion <<= 4;
                } else {
                    const AomVarianceFnPtr* fn_ptr = pcs->tf_ctrls.sub_sampling_shift ? &svt_aom_mefn_ptr[BLOCK_32X16]
                                                                                      : &svt_aom_mefn_ptr[BLOCK_32X32];

                    unsigned int sse;

                    distortion = fn_ptr->vf_hbd_10(CONVERT_TO_BYTEPTR(pred_y_ptr),
                                                   stride_pred[PLANE_Y] << pcs->tf_ctrls.sub_sampling_shift,
                                                   CONVERT_TO_BYTEPTR(src_y_ptr),
                                                   stride_src[PLANE_Y] << pcs->tf_ctrls.sub_sampling_shift,
                                                   &sse)
                        << pcs->tf_ctrls.sub_sampling_shift;
                }
            }
            ctx->tf_32x32_block_error[ctx->idx_32x32] = distortion;
        }
    }
}

static void set_hme_search_params_mctf(MeContext* ctx, uint8_t hme_search_level) {
    switch (hme_search_level) {
    case 0:
        ctx->hme_l0_sa.sa_min.width  = ctx->hme_l0_sa_default_tf.sa_min.width;
        ctx->hme_l0_sa.sa_min.height = ctx->hme_l0_sa_default_tf.sa_min.height;
        ctx->hme_l0_sa.sa_max.width  = ctx->hme_l0_sa_default_tf.sa_max.width;
        ctx->hme_l0_sa.sa_max.height = ctx->hme_l0_sa_default_tf.sa_max.height;
        break;
    case 1:
        ctx->hme_l0_sa.sa_min.width  = ctx->hme_l0_sa_default_tf.sa_min.width << 1;
        ctx->hme_l0_sa.sa_min.height = ctx->hme_l0_sa_default_tf.sa_min.height << 1;
        ctx->hme_l0_sa.sa_max.width  = ctx->hme_l0_sa_default_tf.sa_max.width << 2;
        ctx->hme_l0_sa.sa_max.height = ctx->hme_l0_sa_default_tf.sa_max.height << 2;
        break;

    default:
        assert(0);
        break;
    }
}

enum { TF_TEXTURE_NOISE_LIMIT = 45426 };

static void tf_keep_texture(const uint8_t* src, const uint16_t* src16, int stride, const uint32_t* accum,
                            const uint16_t* count, int noise_log1p_fp16, int16_t* coeff) {
    const int sigma_q8     = tf_sigma_q8(noise_log1p_fp16);
    const int noise_energy = (sigma_q8 * sigma_q8 * 196) >> (src16 ? 12 : 16);
    const int cap          = AOMMIN(28, (TF_TEXTURE_NOISE_LIMIT - AOMMAX(0, noise_log1p_fp16)) / 768);
    for (int by = 0; by < TF_BH; by += 16) {
        for (int bx = 0; bx < TF_BW; bx += 16) {
            const int weight = count[by * TF_BW + bx];
            if (weight <= TF_PLANEWISE_FILTER_WEIGHT_SCALE) {
                continue;
            }
            int64_t dot   = 0;
            int     power = 0;
            for (int y = by; y < by + 14; y += 2) {
                for (int x = bx; x < bx + 14; x += 2) {
                    const int i  = y * stride + x;
                    const int k  = y * TF_BW + x;
                    const int s  = src16 ? src16[i] : src[i];
                    const int dx = (src16 ? src16[i + 2] : src[i + 2]) - s;
                    const int dy = (src16 ? src16[i + 2 * stride] : src[i + 2 * stride]) - s;
                    const int px = (int)accum[k + 2] - (int)accum[k];
                    const int py = (int)accum[k + 2 * TF_BW] - (int)accum[k];
                    power += dx * dx + dy * dy;
                    dot += (int64_t)dx * px + (int64_t)dy * py;
                }
            }
            const int64_t loss = (int64_t)(power - 2 * noise_energy) * weight - dot;
            if (loss <= 0 || !power) {
                continue;
            }
            coeff[(by / 16) * 4 + bx / 16] = (int16_t)AOMMIN(cap, 128 * loss / ((int64_t)power * weight));
        }
    }
}

static void tf_apply_texture(PictureParentControlSet* pcs, const EbPictureBufferDesc* src, EbPictureBufferDesc* pic,
                             uint16_t* hbd, int planes) {
    const int           width  = AOMMIN(pic->width, src->width);
    const int           height = AOMMIN(pic->height, src->height);
    const int           cols   = (pic->width + TF_BW - 1) / TF_BW;
    const int           refs   = pcs->past_altref_nframes + pcs->future_altref_nframes + 1;
    const TfChromaGrid* grid   = pcs->tf_chroma_grids + pcs->past_altref_nframes;
    for (int y = 0; y < height; y++) {
        const int ry = (y + 8) / 16;
        const int wy = (2 * y + 17) & 31;
        for (int x = 0; x < width;) {
            const int rx = (x + 8) / 16;
            int       value[2];
            for (int i = 0; i < 2; i++) {
                int bx = CLIP3(0, (width - 1) / 16, rx - 1 + i);
                int t  = 0;
                for (int j = 0; j < 2; j++) {
                    int by  = CLIP3(0, (height - 1) / 16, ry - 1 + j);
                    int pos = ((by / 4) * cols + bx / 4) * refs * planes;
                    t += (j ? wy : 32 - wy) * grid[pos].bias[(by % 4) * 4 + bx % 4];
                }
                value[i] = t;
            }
            const int end = AOMMIN(width, rx * 16 + 8);
            if (!(value[0] | value[1])) {
                x = end;
                continue;
            }
            for (; x < end; x++) {
                const int wx    = (2 * x + 17) & 31;
                const int alpha = (32 - wx) * value[0] + wx * value[1];
                const int i     = y * pic->y_stride + x;
                const int v     = hbd ? hbd[i] : pic->y_buffer[i];
                const int orig  = tf_source_luma(src, x, y, hbd != NULL);
                const int z     = v + ROUND_POWER_OF_TWO_SIGNED((orig - v) * alpha, 15);
                if (hbd) {
                    hbd[i] = z;
                } else {
                    pic->y_buffer[i] = z;
                }
            }
        }
    }
}

// Produce the filtered alt-ref picture
// - core function
static EbErrorType produce_temporally_filtered_pic(PictureParentControlSet** pcs_list,
                                                   EbPictureBufferDesc** list_input_picture_ptr, uint8_t index_center,
                                                   MotionEstimationContext_t* me_context_ptr,
                                                   const int32_t* noise_levels_log1p_fp16, int32_t segment_index,
                                                   bool is_highbd) {
    DECLARE_ALIGNED(16, uint32_t, accumulator[BLK_PELS * MAX_PLANES]);
    DECLARE_ALIGNED(16, uint16_t, counter[BLK_PELS * MAX_PLANES]);
    uint32_t* accum[MAX_PLANES] = {accumulator, accumulator + BLK_PELS, accumulator + (BLK_PELS << 1)};
    uint16_t* count[MAX_PLANES] = {counter, counter + BLK_PELS, counter + (BLK_PELS << 1)};

    EbByte                   predictor                 = {NULL};
    uint16_t*                predictor_16bit           = {NULL};
    PictureParentControlSet* centre_pcs                = pcs_list[index_center];
    SequenceControlSet*      scs                       = centre_pcs->scs;
    EbPictureBufferDesc*     input_picture_ptr_central = list_input_picture_ptr[index_center];
    MeContext*               ctx                       = me_context_ptr->me_ctx;

    // Prep 8bit source if 8bit content or using 8bit for subpel
    if (!is_highbd || ctx->tf_ctrls.use_8bit_subpel) {
        EB_MALLOC_ALIGNED_ARRAY(predictor, BLK_PELS * MAX_PLANES);
    }

    if (is_highbd) {
        EB_MALLOC_ALIGNED_ARRAY(predictor_16bit, BLK_PELS * MAX_PLANES);
    }
    EbByte pred[MAX_PLANES] = {
        predictor, ADD_OFFSET_OR_NULL(predictor, BLK_PELS), ADD_OFFSET_OR_NULL(predictor, BLK_PELS << 1)};
    uint16_t* pred_16bit[MAX_PLANES] = {predictor_16bit,
                                        ADD_OFFSET_OR_NULL(predictor_16bit, BLK_PELS),
                                        ADD_OFFSET_OR_NULL(predictor_16bit, BLK_PELS << 1)};
    int       encoder_bit_depth      = scs->static_config.encoder_bit_depth;

    // chroma subsampling
    uint32_t ss_x          = scs->subsampling_x;
    uint32_t ss_y          = scs->subsampling_y;
    uint16_t blk_width_ch  = (uint16_t)TF_BW >> ss_x;
    uint16_t blk_height_ch = (uint16_t)TF_BH >> ss_y;

    uint32_t blk_cols = (uint32_t)(input_picture_ptr_central->width + TF_BW - 1) /
        TF_BW; // I think only the part of the picture
    uint32_t blk_rows = (uint32_t)(input_picture_ptr_central->height + TF_BH - 1) /
        TF_BH; // that fits to the 32x32 blocks are actually filtered

    uint32_t stride[MAX_PLANES] = {
        input_picture_ptr_central->y_stride, input_picture_ptr_central->u_stride, input_picture_ptr_central->v_stride};
    uint32_t stride_pred[MAX_PLANES] = {TF_BW, blk_width_ch, blk_width_ch};
    uint32_t x_seg_idx;
    uint32_t y_seg_idx;
    uint32_t picture_width_in_b64  = blk_cols;
    uint32_t picture_height_in_b64 = blk_rows;
    SEGMENT_CONVERT_IDX_TO_XY(segment_index, x_seg_idx, y_seg_idx, centre_pcs->tf_segments_column_count);
    uint32_t x_b64_start_idx = SEGMENT_START_IDX(x_seg_idx, picture_width_in_b64, centre_pcs->tf_segments_column_count);
    uint32_t x_b64_end_idx   = SEGMENT_END_IDX(x_seg_idx, picture_width_in_b64, centre_pcs->tf_segments_column_count);
    uint32_t y_b64_start_idx = SEGMENT_START_IDX(y_seg_idx, picture_height_in_b64, centre_pcs->tf_segments_row_count);
    uint32_t y_b64_end_idx   = SEGMENT_END_IDX(y_seg_idx, picture_height_in_b64, centre_pcs->tf_segments_row_count);

    // first position of the frame buffer according to the index center
    EbByte src_center_ptr_start[MAX_PLANES] = {
        input_picture_ptr_central->y_buffer, input_picture_ptr_central->u_buffer, input_picture_ptr_central->v_buffer};

    uint16_t* altref_buffer_highbd_start[MAX_PLANES] = {
        ADD_OFFSET_OR_NULL(centre_pcs->altref_buffer_highbd[PLANE_Y],
                           input_picture_ptr_central->border * input_picture_ptr_central->y_stride +
                               input_picture_ptr_central->border),
        ADD_OFFSET_OR_NULL(centre_pcs->altref_buffer_highbd[PLANE_U],
                           (input_picture_ptr_central->border >> ss_y) * input_picture_ptr_central->u_stride +
                               (input_picture_ptr_central->border >> ss_x)),
        ADD_OFFSET_OR_NULL(centre_pcs->altref_buffer_highbd[PLANE_V],
                           (input_picture_ptr_central->border >> ss_y) * input_picture_ptr_central->v_stride +
                               (input_picture_ptr_central->border >> ss_x)),
    };
    int decay_control[MAX_PLANES];
    // For tune VQ and alt-SSIM tuning when tune SSIM is active, force the lowest level of decay control
    if ((scs->vq_ctrls.sharpness_ctrls.tf && centre_pcs->is_noise_level && scs->calculate_variance &&
        centre_pcs->pic_avg_variance < VQ_PIC_AVG_VARIANCE_TH) || scs->static_config.tune == TUNE_VQ ||
        (scs->static_config.alt_ssim_tuning && scs->static_config.tune == TUNE_SSIM)) {
        decay_control[PLANE_Y] = 1;
        decay_control[PLANE_U] = 1;
        decay_control[PLANE_V] = 1;
    } else {
        decay_control[PLANE_Y] = 3;
        decay_control[PLANE_U] = 6;
        decay_control[PLANE_V] = 6;

        if (centre_pcs->slice_type != I_SLICE) {
            int ratio = noise_levels_log1p_fp16[0]
                ? (centre_pcs->filt_to_unfilt_diff * 100) / noise_levels_log1p_fp16[0]
                : 0;

            if (ratio > 150) {
                decay_control[PLANE_Y] += 1;
            }
        }
    }

    // Adjust filtering based on q.
    // Larger q -> stronger filtering -> larger weight.
    // Smaller q -> weaker filtering -> smaller weight.

    // Fixed-QP offsets are use here since final picture QP(s) are not generated @ this early stage
    const int          bit_depth            = scs->static_config.encoder_bit_depth;
    SvtAv1EffectiveQp effective_qp          = svt_av1_get_effective_qp(scs, centre_pcs->picture_number);
    int                active_best_quality  = 0;
    int                active_worst_quality = quantizer_to_qindex[effective_qp.qp];
    int       q;
    FP_ASSERT(TF_Q_DECAY_THRESHOLD == 20);
    int offset_idx;
    if (!centre_pcs->is_ref) {
        offset_idx = -1;
    } else if (centre_pcs->idr_flag) {
        offset_idx = 0;
    } else {
        offset_idx = MIN(centre_pcs->temporal_layer_index + 1, FIXED_QP_OFFSET_COUNT - 1);
    }

    // Fixed-QP offsets are use here since final picture QP(s) are not generated @ this early stage
    int32_t q_val_fp8 = svt_av1_convert_qindex_to_q_fp8(active_worst_quality, bit_depth);

    const int32_t q_val_target_fp8 = (offset_idx == -1)
        ? q_val_fp8
        : MAX(q_val_fp8 - (q_val_fp8 * percents[centre_pcs->hierarchical_levels <= 4][offset_idx] / 100), 0);

    const int32_t delta_qindex_f = svt_av1_compute_qdelta_fp(q_val_fp8, q_val_target_fp8, bit_depth);
    active_best_quality          = (int32_t)(active_worst_quality + delta_qindex_f);
    q                            = active_best_quality;

    FP_ASSERT(q < (1 << 20));
    // Max q_factor is 255, therefore the upper bound of q_decay is 8.
    // We do not need a clip here.
    //q_decay = 0.5 * pow((double)q / 64, 2);
    FP_ASSERT(q < (1 << 15));
    uint32_t q_decay_fp8 = 256;
    if (q >= TF_QINDEX_CUTOFF) {
        q_decay_fp8 = (q * q) >> 5;
    } else {
        q_decay_fp8 = MAX(q << 2, 1);
    }
    /*Calculation of log and dceay_factor possible to move to estimate_noise() and calculate one time for GOP*/
    //decay_control * (0.7 + log1p(noise_levels[PLANE_Y]))
    const int32_t n_decay_fp10      = svt_aom_tf_n_decay_fp10(decay_control[PLANE_Y], noise_levels_log1p_fp16[PLANE_Y]);
    const int32_t static_decay_fp10 = 2 * svt_aom_tf_n_decay_fp10(decay_control[PLANE_Y], 0);
    //2 * n_decay * n_decay * q_decay * (s_decay always is 1);
    /*
         * TF STRENGTH CALCULATION
         */
    // Get the frame update type for the current frame
    const uint32_t frame_update_type = svt_aom_get_frame_update_type(centre_pcs);

    if (scs->static_config.enable_tf != 2) {
        // tf_shift_factor is manually adjusted by the user via --tf-strength
        // 10 + (4 - 0) = 14 (8x weaker)
        // 10 + (4 - 1) = 13 (4x weaker)
        // 10 + (4 - 2) = 12 (2x weaker)
        // 10 + (4 - 3) = 11 (default)
        // 10 + (4 - 4) = 10 (2x stronger)
        const uint8_t tf_shift_factor = 10 + (4 - scs->static_config.tf_strength);
        assert(tf_shift_factor <= 14);

        // kf_tf_shift_factor is manually adjusted by the user via --kf-tf-strength
        // 10 + (4 - (0)) = 14 (Disables alt-ref TF on keyframes)
        // 10 + (4 - (1)) = 13 (4x weaker, HDR default)
        // 10 + (4 - (2)) = 12 (2x weaker)
        // 10 + (4 - (3)) = 11 (mainline default)
        // 10 + (4 - (4)) = 10 (2x stronger)
        const uint8_t kf_tf_shift_factor = 10 + (4 - scs->static_config.kf_tf_strength);
        assert(kf_tf_shift_factor <= 14);

        /* mainline behavior: kf_tf_shift_factor is 1 + tf strength when using Tune 0 (VQ)
        uint8_t kf_tf_shift_factor = tf_shift_factor;

        if (scs->vq_ctrls.sharpness_ctrls.tf) {
            kf_tf_shift_factor = MIN(14, kf_tf_shift_factor + 1);
        }
        */

        // when kf_tf_shift_factor is 14, we disable tf on keyframes
        if (frame_update_type == SVT_AV1_KF_UPDATE && kf_tf_shift_factor == 14) {
            ctx->tf_decay_factor_fp16[PLANE_Y] = 0;
            ctx->tf_decay_factor_fp16[PLANE_U] = 0;
            ctx->tf_decay_factor_fp16[PLANE_V] = 0;
        } else if (frame_update_type == SVT_AV1_KF_UPDATE) {
            svt_av1_calculate_decay_factor(ctx->tf_decay_factor_fp16,
                                           n_decay_fp10,
                                           q_decay_fp8,
                                           decay_control[PLANE_U],
                                           decay_control[PLANE_V],
                                           noise_levels_log1p_fp16,
                                           kf_tf_shift_factor,
                                           ctx->tf_chroma);
        } else {
            svt_av1_calculate_decay_factor(ctx->tf_decay_factor_fp16,
                                           n_decay_fp10,
                                           q_decay_fp8,
                                           decay_control[PLANE_U],
                                           decay_control[PLANE_V],
                                           noise_levels_log1p_fp16,
                                           tf_shift_factor,
                                           ctx->tf_chroma);
        }
    }
    const int planes = ctx->tf_chroma ? MAX_PLANES : 1;
    const int refs = centre_pcs->past_altref_nframes + centre_pcs->future_altref_nframes + 1;
    for (uint32_t blk_row = y_b64_start_idx; blk_row < y_b64_end_idx; blk_row++) {
        for (uint32_t blk_col = x_b64_start_idx; blk_col < x_b64_end_idx; blk_col++) {
            int blk_y_src_offset  = (blk_col * TF_BW) + (blk_row * TF_BH) * stride[PLANE_Y];
            int blk_ch_src_offset = (blk_col * blk_width_ch) + (blk_row * blk_height_ch) * stride[PLANE_U];

            // reset accumulator and count
            memset(accumulator, 0, BLK_PELS * MAX_PLANES * sizeof(accumulator[0]));
            memset(counter, 0, BLK_PELS * MAX_PLANES * sizeof(counter[0]));

            TfChromaGrid* grids = ADD_OFFSET_OR_NULL(centre_pcs->tf_chroma_grids,
                                                     (blk_row * blk_cols + blk_col) * planes * refs);
            if (grids) {
                for (int plane = PLANE_Y; plane < planes; ++plane) {
                    for (int i = 0; i < 16; ++i) {
                        grids[plane * refs + index_center].weight[i] = TF_PLANEWISE_FILTER_WEIGHT_SCALE;
                    }
                }
            }

            // Central filtering assigns the whole padded 64x64 luma tile and
            // active chroma rectangle before reference filtering reads them.
            // Disabled chroma and the unused chroma tail are never consumed.

            EbByte    src_center_ptr[MAX_PLANES]           = {NULL};
            uint16_t* altref_buffer_highbd_ptr[MAX_PLANES] = {NULL};
            // Prep 8bit source if 8bit content or using 8bit for subpel
            if (!is_highbd || ctx->tf_ctrls.use_8bit_subpel) {
                src_center_ptr[PLANE_Y] = src_center_ptr_start[PLANE_Y] + blk_y_src_offset;
                if (ctx->tf_chroma) {
                    src_center_ptr[PLANE_U] = src_center_ptr_start[PLANE_U] + blk_ch_src_offset;
                    src_center_ptr[PLANE_V] = src_center_ptr_start[PLANE_V] + blk_ch_src_offset;
                }
            }

            if (is_highbd) {
                altref_buffer_highbd_ptr[PLANE_Y] = altref_buffer_highbd_start[PLANE_Y] + blk_y_src_offset;
                if (ctx->tf_chroma) {
                    altref_buffer_highbd_ptr[PLANE_U] = altref_buffer_highbd_start[PLANE_U] + blk_ch_src_offset;
                    altref_buffer_highbd_ptr[PLANE_V] = altref_buffer_highbd_start[PLANE_V] + blk_ch_src_offset;
                }
            }

            if (!is_highbd) {
                apply_filtering_central(
                    ctx, input_picture_ptr_central, src_center_ptr, accum, count, TF_BW, TF_BH, ss_x, ss_y);
            }
#if CONFIG_ENABLE_HIGH_BIT_DEPTH
            else {
                apply_filtering_central_highbd(
                    ctx, input_picture_ptr_central, altref_buffer_highbd_ptr, accum, count, TF_BW, TF_BH, ss_x, ss_y);
            }
#endif

            // 1st segment: past pics - from closest to farthest
            // 2nd segment: current pic
            // 3rd segment: future pics - from closest to farthest

            const int start_frame_index[3] = {0, centre_pcs->past_altref_nframes, centre_pcs->past_altref_nframes + 1};

            const int end_frame_index[3] = {centre_pcs->past_altref_nframes - 1,
                                            centre_pcs->past_altref_nframes,
                                            centre_pcs->past_altref_nframes + centre_pcs->future_altref_nframes};

            for (int segment_idx = 0; segment_idx < 3; segment_idx++) {
                for (int frame_index = start_frame_index[segment_idx]; frame_index <= end_frame_index[segment_idx];
                     frame_index     = frame_index + me_context_ptr->me_ctx->tf_ctrls.ref_frame_factor) {
                    // Use ahd-error to central/avg to identify/skip outlier ref-frame(s)
                    if (frame_index != index_center) {
                        uint32_t low_ahd_err = centre_pcs->aligned_width * centre_pcs->aligned_height;
                        uint8_t  th          = (centre_pcs->slice_type == I_SLICE) ? 20 : 40;
                        if (pcs_list[frame_index]->tf_ahd_error_to_central >
                                low_ahd_err && // error to central high enough
                            ((int)(((int)pcs_list[frame_index]->tf_ahd_error_to_central -
                                    (int)centre_pcs->tf_avg_ahd_error) *
                                   100)) >
                                (th *
                                 (int)centre_pcs
                                     ->tf_avg_ahd_error)) { // ahd_error_to_central higher than tf_avg_ahd_error by x%
                            continue;
                        }

                        uint32_t bright_change_region_cnt = 0;
                        for (uint32_t region_in_picture_width_index = 0;
                             region_in_picture_width_index < scs->picture_analysis_number_of_regions_per_width;
                             region_in_picture_width_index++) { // loop over horizontal regions
                            for (uint32_t region_in_picture_height_index = 0;
                                 region_in_picture_height_index < scs->picture_analysis_number_of_regions_per_height;
                                 region_in_picture_height_index++) { // loop over vertical regions

                                if (ABS((int)pcs_list[frame_index]
                                            ->average_intensity_per_region[region_in_picture_width_index]
                                                                          [region_in_picture_height_index] -
                                        (int)centre_pcs->average_intensity_per_region[region_in_picture_width_index]
                                                                                     [region_in_picture_height_index]) >
                                        2 &&
                                    pcs_list[frame_index]->avg_luma != centre_pcs->tf_avg_luma) {
                                    bright_change_region_cnt++;
                                }
                            }
                        }
                        if (bright_change_region_cnt >= ((14 * scs->picture_analysis_number_of_regions_per_width *
                                                          scs->picture_analysis_number_of_regions_per_height) /
                                                         16)) {
                            continue;
                        }
                    }
                    // ------------
                    // Step 1: motion estimation + compensation
                    // ------------
                    me_context_ptr->me_ctx->tf_frame_index  = frame_index;
                    me_context_ptr->me_ctx->tf_index_center = index_center;
                    if (frame_index != index_center) {
                        // Initialize ME context
                        create_me_context_and_picture_control(me_context_ptr,
                                                              pcs_list[frame_index],
                                                              pcs_list[index_center],
                                                              input_picture_ptr_central,
                                                              blk_row,
                                                              blk_col);
                        ctx->num_of_list_to_search       = 1;
                        ctx->num_of_ref_pic_to_search[0] = 1;
                        ctx->num_of_ref_pic_to_search[1] = 0;
                        ctx->temporal_layer_index        = centre_pcs->temporal_layer_index;
                        ctx->is_ref                      = centre_pcs->is_ref;

                        EbPaReferenceObject* ref_object        = (EbPaReferenceObject*)ctx->alt_ref_reference_ptr;
                        ctx->me_ds_ref_array[0][0].picture_ptr = ref_object->input_padded_pic;
                        ctx->me_ds_ref_array[0][0].sixteenth_picture_ptr =
                            ref_object->sixteenth_downsampled_picture_ptr;
                        ctx->me_ds_ref_array[0][0].quarter_picture_ptr = ref_object->quarter_downsampled_picture_ptr;
                        ctx->me_ds_ref_array[0][0].picture_number      = ref_object->picture_number;
                        ctx->tf_me_exit_th                             = centre_pcs->tf_ctrls.me_exit_th;
                        ;
                        ctx->tf_use_pred_64x64_only_th = centre_pcs->tf_ctrls.use_pred_64x64_only_th;
                        ctx->tf_subpel_early_exit_th   = centre_pcs->tf_ctrls.subpel_early_exit_th;
                        // Perform ME - context_ptr will store the outputs (MVs, buffers, etc)
                        // Block-based MC using open-loop HME + refinement
                        // set default hme search params
                        set_hme_search_params_mctf(ctx, 0);
                        svt_aom_motion_estimation_b64(centre_pcs,
                                                      (uint32_t)blk_row * blk_cols + blk_col,
                                                      (uint32_t)blk_col * TF_BW, // x block
                                                      (uint32_t)blk_row * TF_BH, // y block
                                                      ctx,
                                                      input_picture_ptr_central); // source picture

                        // 64x64 Sub-Pel search
                        tf_64x64_sub_pel_search(centre_pcs,
                                                ctx,
                                                pcs_list[frame_index],
                                                list_input_picture_ptr[frame_index],
                                                pred,
                                                pred_16bit,
                                                stride_pred,
                                                src_center_ptr,
                                                altref_buffer_highbd_ptr,
                                                stride,
                                                (uint32_t)blk_col * TF_BW,
                                                (uint32_t)blk_row * TF_BH,
                                                ss_x,
                                                (ctx->tf_ctrls.use_8bit_subpel) ? EB_EIGHT_BIT : encoder_bit_depth);

                        if (scs->static_config.enable_tf == 2) {
                            const EbPictureBufferDesc* ref             = list_input_picture_ptr[frame_index];
                            int32_t                    luma_decay_fp10 = n_decay_fp10;
                            if (n_decay_fp10 > static_decay_fp10 &&
                                tf_is_mostly_static(src_center_ptr_start[PLANE_Y] + blk_y_src_offset,
                                                    stride[PLANE_Y],
                                                    ref->y_buffer + blk_row * TF_BH * ref->y_stride + blk_col * TF_BW,
                                                    ref->y_stride)) {
                                luma_decay_fp10 = static_decay_fp10;
                            }
                            uint8_t adaptive_tf_shift_factor = calculate_tf_shift_factor(ctx);
                            assert(adaptive_tf_shift_factor <= 14);
                            const uint8_t kf_tf_shift_factor = CLIP3(0, 14, adaptive_tf_shift_factor + 1);
                            assert(kf_tf_shift_factor <= 14);

                            if (frame_update_type == SVT_AV1_KF_UPDATE && kf_tf_shift_factor == 14) {
                                ctx->tf_decay_factor_fp16[PLANE_Y] = 0;
                                ctx->tf_decay_factor_fp16[PLANE_U] = 0;
                                ctx->tf_decay_factor_fp16[PLANE_V] = 0;
                            } else if (frame_update_type == SVT_AV1_KF_UPDATE) {
                                svt_av1_calculate_decay_factor(ctx->tf_decay_factor_fp16,
                                                               luma_decay_fp10,
                                                               q_decay_fp8,
                                                               decay_control[PLANE_U],
                                                               decay_control[PLANE_V],
                                                               noise_levels_log1p_fp16,
                                                               kf_tf_shift_factor,
                                                               ctx->tf_chroma);
                            } else {
                                svt_av1_calculate_decay_factor(ctx->tf_decay_factor_fp16,
                                                               luma_decay_fp10,
                                                               q_decay_fp8,
                                                               decay_control[PLANE_U],
                                                               decay_control[PLANE_V],
                                                               noise_levels_log1p_fp16,
                                                               adaptive_tf_shift_factor,
                                                               ctx->tf_chroma);
                            }
                        }

                        if (ctx->tf_use_pred_64x64_only_th &&
                            (ctx->tf_use_pred_64x64_only_th == (uint8_t)~0 || tf_use_64x64_pred(ctx))) {
                            // Perform MC using the information acquired using the ME step
                            tf_64x64_inter_prediction(centre_pcs,
                                                      ctx,
                                                      pcs_list[frame_index],
                                                      list_input_picture_ptr[frame_index],
                                                      pred,
                                                      pred_16bit,
                                                      (uint32_t)blk_col * TF_BW,
                                                      (uint32_t)blk_row * TF_BH,
                                                      ss_x,
                                                      encoder_bit_depth);
                            convert_64x64_info_to_32x32_info(centre_pcs,
                                                             ctx,
                                                             pred,
                                                             pred_16bit,
                                                             stride_pred,
                                                             src_center_ptr,
                                                             altref_buffer_highbd_ptr,
                                                             stride,
                                                             is_highbd);
                        } else {
                            const bool   allow_64x64 = ctx->tf_64x64_block_error < (1 << 18);
                            TfParentCost parent      = {ctx->tf_64x64_mv_x, ctx->tf_64x64_mv_y, 0};
                            // 32x32 Sub-Pel search
                            for (int block_row = 0; block_row < 2; block_row++) {
                                for (int block_col = 0; block_col < 2; block_col++) {
                                    ctx->idx_32x32 = block_col + (block_row << 1);

                                    tf_32x32_sub_pel_search(
                                        centre_pcs,
                                        ctx,
                                        pcs_list[frame_index],
                                        list_input_picture_ptr[frame_index],
                                        pred,
                                        pred_16bit,
                                        stride_pred,
                                        src_center_ptr,
                                        altref_buffer_highbd_ptr,
                                        stride,
                                        (uint32_t)blk_col * TF_BW,
                                        (uint32_t)blk_row * TF_BH,
                                        ss_x,
                                        (ctx->tf_ctrls.use_8bit_subpel) ? EB_EIGHT_BIT : encoder_bit_depth,
                                        allow_64x64 ? &parent : NULL);
                                }
                            }

                            uint64_t sum_32x32_block_error = ctx->tf_32x32_block_error[0] +
                                ctx->tf_32x32_block_error[1] + ctx->tf_32x32_block_error[2] +
                                ctx->tf_32x32_block_error[3];
                            if (allow_64x64 && parent.error * 7 < sum_32x32_block_error * 8) {
                                tf_64x64_inter_prediction(centre_pcs,
                                                          ctx,
                                                          pcs_list[frame_index],
                                                          list_input_picture_ptr[frame_index],
                                                          pred,
                                                          pred_16bit,
                                                          (uint32_t)blk_col * TF_BW,
                                                          (uint32_t)blk_row * TF_BH,
                                                          ss_x,
                                                          encoder_bit_depth);
                                convert_64x64_info_to_32x32_info(centre_pcs,
                                                                 ctx,
                                                                 pred,
                                                                 pred_16bit,
                                                                 stride_pred,
                                                                 src_center_ptr,
                                                                 altref_buffer_highbd_ptr,
                                                                 stride,
                                                                 is_highbd);
                            } else {
                                // 16x16 Sub-Pel search, and 32x32 partitioning
                                for (int block_row = 0; block_row < 2; block_row++) {
                                    for (int block_col = 0; block_col < 2; block_col++) {
                                        ctx->idx_32x32 = block_col + (block_row << 1);
                                        if (ctx->tf_32x32_block_error[ctx->idx_32x32] <
                                            centre_pcs->tf_ctrls.pred_error_32x32_th) {
                                            ctx->tf_32x32_block_split_flag[ctx->idx_32x32] = 0;
                                            memset(&ctx->tf_16x16_block_split_flag[ctx->idx_32x32][0],
                                                   0,
                                                   sizeof(ctx->tf_16x16_block_split_flag[ctx->idx_32x32][0]) * 4);
                                        } else {
                                            TfSplitCosts costs[4];
                                            tf_16x16_sub_pel_search(
                                                centre_pcs,
                                                ctx,
                                                pcs_list[frame_index],
                                                list_input_picture_ptr[frame_index],
                                                pred,
                                                pred_16bit,
                                                stride_pred,
                                                src_center_ptr,
                                                altref_buffer_highbd_ptr,
                                                stride,
                                                (uint32_t)blk_col * TF_BW,
                                                (uint32_t)blk_row * TF_BH,
                                                ss_x,
                                                (ctx->tf_ctrls.use_8bit_subpel) ? EB_EIGHT_BIT : encoder_bit_depth,
                                                costs);

                                            if (ctx->tf_ctrls.enable_8x8_pred) {
                                                tf_8x8_sub_pel_search(
                                                    centre_pcs,
                                                    ctx,
                                                    pcs_list[frame_index],
                                                    list_input_picture_ptr[frame_index],
                                                    pred,
                                                    pred_16bit,
                                                    stride_pred,
                                                    src_center_ptr,
                                                    altref_buffer_highbd_ptr,
                                                    stride,
                                                    (uint32_t)blk_col * TF_BW,
                                                    (uint32_t)blk_row * TF_BH,
                                                    ss_x,
                                                    (ctx->tf_ctrls.use_8bit_subpel) ? EB_EIGHT_BIT : encoder_bit_depth,
                                                    costs);
                                            }

                                            // Derive tf_32x32_block_split_flag
                                            derive_tf_32x32_block_split_flag(ctx, costs);
                                        }
                                        // Perform MC using the information acquired using the ME step
                                        tf_32x32_inter_prediction(centre_pcs,
                                                                  ctx,
                                                                  pcs_list[frame_index],
                                                                  list_input_picture_ptr[frame_index],
                                                                  pred,
                                                                  pred_16bit,
                                                                  (uint32_t)blk_col * TF_BW,
                                                                  (uint32_t)blk_row * TF_BH,
                                                                  ss_x,
                                                                  encoder_bit_depth);
                                    }
                                }
                            }
                        }

                        if (ctx->tf_decay_factor_fp16[PLANE_Y]) {
                            tf_match_luma(src_center_ptr[PLANE_Y],
                                          altref_buffer_highbd_ptr[PLANE_Y],
                                          stride[PLANE_Y],
                                          pred[PLANE_Y],
                                          pred_16bit[PLANE_Y],
                                          ADD_OFFSET_OR_NULL(grids, frame_index),
                                          frame_update_type == SVT_AV1_KF_UPDATE);
                        }

                        if (ctx->tf_chroma) {
                            for (int plane = PLANE_U; plane <= PLANE_V; ++plane) {
                                if (ctx->tf_decay_factor_fp16[plane]) {
                                    svt_aom_tf_match_chroma(src_center_ptr[plane],
                                                            altref_buffer_highbd_ptr[plane],
                                                            stride[plane],
                                                            pred[plane],
                                                            pred_16bit[plane],
                                                            ss_x,
                                                            ADD_OFFSET_OR_NULL(grids, plane * refs + frame_index));
                                }
                            }
                        }

                        for (int block_row = 0; block_row < 2; block_row++) {
                            for (int block_col = 0; block_col < 2; block_col++) {
                                ctx->tf_block_col = block_col;
                                ctx->tf_block_row = block_row;

                                apply_filtering_block_plane_wise(ctx,
                                                                 block_row,
                                                                 block_col,
                                                                 src_center_ptr,
                                                                 altref_buffer_highbd_ptr,
                                                                 pred,
                                                                 pred_16bit,
                                                                 accum,
                                                                 count,
                                                                 stride,
                                                                 stride_pred,
                                                                 TF_BW >> 1,
                                                                 TF_BH >> 1,
                                                                 ss_x,
                                                                 ss_y,
                                                                 encoder_bit_depth);
                            }
                        }
                        if (grids) {
                            for (int plane = PLANE_Y; plane < planes; ++plane) {
                                TfChromaGrid* g = grids + plane * refs;
                                tf_save_weights(g + frame_index, g + index_center, count[plane], stride_pred[plane]);
                            }
                        }
                    }
                }
            }

            if (grids && frame_update_type == SVT_AV1_KF_UPDATE &&
                noise_levels_log1p_fp16[PLANE_Y] < TF_TEXTURE_NOISE_LIMIT) {
                tf_keep_texture(src_center_ptr[PLANE_Y],
                                is_highbd ? altref_buffer_highbd_ptr[PLANE_Y] : NULL,
                                stride[PLANE_Y],
                                accum[PLANE_Y],
                                count[PLANE_Y],
                                noise_levels_log1p_fp16[PLANE_Y],
                                grids[index_center].bias);
            }

            // Normalize filter output to produce temporally filtered frame
            get_final_filtered_pixels(ctx,
                                      src_center_ptr_start,
                                      altref_buffer_highbd_start,
                                      accum,
                                      count,
                                      stride,
                                      blk_y_src_offset,
                                      blk_ch_src_offset,
                                      blk_width_ch,
                                      blk_height_ch,
                                      is_highbd);
        }
    }
    // Prep 8bit source if 8bit content or using 8bit for subpel
    if (!is_highbd || ctx->tf_ctrls.use_8bit_subpel) {
        EB_FREE_ALIGNED_ARRAY(predictor);
    }

    if (is_highbd) {
        EB_FREE_ALIGNED_ARRAY(predictor_16bit);
    }
    return EB_ErrorNone;
}

// Produce the filtered alt-ref picture for low delay mode
// - core function
static EbErrorType produce_temporally_filtered_pic_ld(PictureParentControlSet** pcs_list,
                                                      EbPictureBufferDesc**     list_input_picture_ptr,
                                                      uint8_t index_center, MotionEstimationContext_t* me_context_ptr,
                                                      const int32_t* noise_levels_log1p_fp16, int32_t segment_index,
                                                      bool is_highbd) {
    DECLARE_ALIGNED(16, uint32_t, accumulator[BLK_PELS * MAX_PLANES]);
    DECLARE_ALIGNED(16, uint16_t, counter[BLK_PELS * MAX_PLANES]);
    uint32_t* accum[MAX_PLANES] = {accumulator, accumulator + BLK_PELS, accumulator + (BLK_PELS << 1)};
    uint16_t* count[MAX_PLANES] = {counter, counter + BLK_PELS, counter + (BLK_PELS << 1)};

    EbByte                   predictor                 = {NULL};
    uint16_t*                predictor_16bit           = {NULL};
    PictureParentControlSet* centre_pcs                = pcs_list[index_center];
    SequenceControlSet*      scs                       = centre_pcs->scs;
    EbPictureBufferDesc*     input_picture_ptr_central = list_input_picture_ptr[index_center];
    MeContext*               ctx                       = me_context_ptr->me_ctx;

    // Prep 8bit source if 8bit content or using 8bit for subpel
    if (!is_highbd || ctx->tf_ctrls.use_8bit_subpel) {
        EB_MALLOC_ALIGNED_ARRAY(predictor, BLK_PELS * MAX_PLANES);
    }

    if (is_highbd) {
        EB_MALLOC_ALIGNED_ARRAY(predictor_16bit, BLK_PELS * MAX_PLANES);
    }
    EbByte pred[MAX_PLANES] = {
        predictor, ADD_OFFSET_OR_NULL(predictor, BLK_PELS), ADD_OFFSET_OR_NULL(predictor, BLK_PELS << 1)};
    uint16_t* pred_16bit[MAX_PLANES] = {predictor_16bit,
                                        ADD_OFFSET_OR_NULL(predictor_16bit, BLK_PELS),
                                        ADD_OFFSET_OR_NULL(predictor_16bit, BLK_PELS << 1)};
    int       encoder_bit_depth      = scs->static_config.encoder_bit_depth;

    // chroma subsampling
    uint32_t ss_x          = scs->subsampling_x;
    uint32_t ss_y          = scs->subsampling_y;
    uint16_t blk_width_ch  = (uint16_t)TF_BW >> ss_x;
    uint16_t blk_height_ch = (uint16_t)TF_BH >> ss_y;

    uint32_t blk_cols = (uint32_t)(input_picture_ptr_central->width + TF_BW - 1) /
        TF_BW; // I think only the part of the picture
    uint32_t blk_rows = (uint32_t)(input_picture_ptr_central->height + TF_BH - 1) /
        TF_BH; // that fits to the 32x32 blocks are actually filtered

    uint32_t stride[MAX_PLANES] = {
        input_picture_ptr_central->y_stride, input_picture_ptr_central->u_stride, input_picture_ptr_central->v_stride};
    uint32_t stride_pred[MAX_PLANES] = {TF_BW, blk_width_ch, blk_width_ch};
    uint32_t x_seg_idx;
    uint32_t y_seg_idx;
    uint32_t picture_width_in_b64  = blk_cols;
    uint32_t picture_height_in_b64 = blk_rows;
    SEGMENT_CONVERT_IDX_TO_XY(segment_index, x_seg_idx, y_seg_idx, centre_pcs->tf_segments_column_count);
    uint32_t x_b64_start_idx = SEGMENT_START_IDX(x_seg_idx, picture_width_in_b64, centre_pcs->tf_segments_column_count);
    uint32_t x_b64_end_idx   = SEGMENT_END_IDX(x_seg_idx, picture_width_in_b64, centre_pcs->tf_segments_column_count);
    uint32_t y_b64_start_idx = SEGMENT_START_IDX(y_seg_idx, picture_height_in_b64, centre_pcs->tf_segments_row_count);
    uint32_t y_b64_end_idx   = SEGMENT_END_IDX(y_seg_idx, picture_height_in_b64, centre_pcs->tf_segments_row_count);

    // first position of the frame buffer according to the index center
    EbByte src_center_ptr_start[MAX_PLANES] = {
        input_picture_ptr_central->y_buffer, input_picture_ptr_central->u_buffer, input_picture_ptr_central->v_buffer};

    uint16_t* altref_buffer_highbd_start[MAX_PLANES] = {
        ADD_OFFSET_OR_NULL(centre_pcs->altref_buffer_highbd[PLANE_Y],
                           input_picture_ptr_central->border * input_picture_ptr_central->y_stride +
                               input_picture_ptr_central->border),
        ADD_OFFSET_OR_NULL(centre_pcs->altref_buffer_highbd[PLANE_U],
                           (input_picture_ptr_central->border >> ss_y) * input_picture_ptr_central->u_stride +
                               (input_picture_ptr_central->border >> ss_x)),
        ADD_OFFSET_OR_NULL(centre_pcs->altref_buffer_highbd[PLANE_V],
                           (input_picture_ptr_central->border >> ss_y) * input_picture_ptr_central->v_stride +
                               (input_picture_ptr_central->border >> ss_x)),
    };
    int decay_control;

    if (scs->vq_ctrls.sharpness_ctrls.tf && centre_pcs->is_noise_level && scs->calculate_variance &&
        centre_pcs->pic_avg_variance < VQ_PIC_AVG_VARIANCE_TH) {
        decay_control = 1;
    } else {
        // Hyper-parameter for filter weight adjustment.
        decay_control = 3;
        // Decrease the filter strength for low QPs
        SvtAv1EffectiveQp effective_qp = svt_av1_get_effective_qp(scs, centre_pcs->picture_number);
        if (effective_qp.qp <= ALT_REF_QP_THRESH) {
            decay_control--;
        }
    }

    FP_ASSERT(TF_Q_DECAY_THRESHOLD == 20);
    const uint32_t q_decay_fp8 = 256;

    /*Calculation of log and dceay_factor possible to move to estimate_noise() and calculate one time for GOP*/
    //decay_control * (0.7 + log1p(noise_levels[PLANE_Y]))
    const int32_t n_decay_fp10 = svt_aom_tf_n_decay_fp10(decay_control, noise_levels_log1p_fp16[PLANE_Y]);
    //2 * n_decay * n_decay * q_decay * (s_decay always is 1);
    /*
     * TF STRENGTH CALCULATION (2)
     */
    // Get the frame update type for the current frame
    const uint32_t frame_update_type = svt_aom_get_frame_update_type(centre_pcs);

    if (scs->static_config.enable_tf == 2) {
        uint8_t adaptive_tf_shift_factor = calculate_tf_shift_factor(ctx);
        assert(adaptive_tf_shift_factor <= 14);
        const uint8_t kf_tf_shift_factor = CLIP3(0, 14, adaptive_tf_shift_factor + 1);
        assert(kf_tf_shift_factor <= 14);

        if (frame_update_type == SVT_AV1_KF_UPDATE && kf_tf_shift_factor == 14) {
            ctx->tf_decay_factor_fp16[PLANE_Y] = 0;
            ctx->tf_decay_factor_fp16[PLANE_U] = 0;
            ctx->tf_decay_factor_fp16[PLANE_V] = 0;
        } else if (frame_update_type == SVT_AV1_KF_UPDATE) {
            svt_av1_calculate_decay_factor(ctx->tf_decay_factor_fp16,
                                           n_decay_fp10,
                                           q_decay_fp8,
                                           decay_control,
                                           decay_control,
                                           noise_levels_log1p_fp16,
                                           kf_tf_shift_factor,
                                           ctx->tf_chroma);
        } else {
            svt_av1_calculate_decay_factor(ctx->tf_decay_factor_fp16,
                                           n_decay_fp10,
                                           q_decay_fp8,
                                           decay_control,
                                           decay_control,
                                           noise_levels_log1p_fp16,
                                           adaptive_tf_shift_factor,
                                           ctx->tf_chroma);
        }
    } else {
        // tf_shift_factor is manually adjusted by the user via --tf-strength
        // 10 + (4 - 0) = 14 (8x weaker)
        // 10 + (4 - 1) = 13 (4x weaker)
        // 10 + (4 - 2) = 12 (2x weaker)
        // 10 + (4 - 3) = 11 (default)
        // 10 + (4 - 4) = 10 (2x stronger)
        const uint8_t tf_shift_factor = 10 + (4 - scs->static_config.tf_strength);
        assert(tf_shift_factor <= 14);

        // kf_tf_shift_factor is manually adjusted by the user via --kf-tf-strength
        // 10 + (4 - (0)) = 14 (Disables alt-ref TF on keyframes)
        // 10 + (4 - (1)) = 13 (4x weaker, HDR default)
        // 10 + (4 - (2)) = 12 (2x weaker)
        // 10 + (4 - (3)) = 11 (mainline default)
        // 10 + (4 - (4)) = 10 (2x stronger)
        const uint8_t kf_tf_shift_factor = 10 + (4 - scs->static_config.kf_tf_strength);
        assert(kf_tf_shift_factor <= 14);

        /* mainline behavior: kf_tf_shift_factor is 1 + tf strength when using Tune 0 (VQ)
        uint8_t kf_tf_shift_factor = tf_shift_factor;

        if (scs->vq_ctrls.sharpness_ctrls.tf) {
            kf_tf_shift_factor = MIN(14, kf_tf_shift_factor + 1);
        }
        */

        // when kf_tf_shift_factor is 14, we disable tf on keyframes
        if (frame_update_type == SVT_AV1_KF_UPDATE && kf_tf_shift_factor == 14) {
            ctx->tf_decay_factor_fp16[PLANE_Y] = 0;
            ctx->tf_decay_factor_fp16[PLANE_U] = 0;
            ctx->tf_decay_factor_fp16[PLANE_V] = 0;
        } else if (frame_update_type == SVT_AV1_KF_UPDATE) {
            svt_av1_calculate_decay_factor(ctx->tf_decay_factor_fp16,
                                           n_decay_fp10,
                                           q_decay_fp8,
                                           decay_control,
                                           decay_control,
                                           noise_levels_log1p_fp16,
                                           kf_tf_shift_factor,
                                           ctx->tf_chroma);
        } else {
            svt_av1_calculate_decay_factor(ctx->tf_decay_factor_fp16,
                                           n_decay_fp10,
                                           q_decay_fp8,
                                           decay_control,
                                           decay_control,
                                           noise_levels_log1p_fp16,
                                           tf_shift_factor,
                                           ctx->tf_chroma);
        }
    }
    for (uint32_t blk_row = y_b64_start_idx; blk_row < y_b64_end_idx; blk_row++) {
        for (uint32_t blk_col = x_b64_start_idx; blk_col < x_b64_end_idx; blk_col++) {
            int blk_y_src_offset  = (blk_col * TF_BW) + (blk_row * TF_BH) * stride[PLANE_Y];
            int blk_ch_src_offset = (blk_col * blk_width_ch) + (blk_row * blk_height_ch) * stride[PLANE_U];

            // reset accumulator and count
            memset(accumulator, 0, BLK_PELS * MAX_PLANES * sizeof(accumulator[0]));
            memset(counter, 0, BLK_PELS * MAX_PLANES * sizeof(counter[0]));
            EbByte    src_center_ptr[MAX_PLANES]           = {NULL};
            uint16_t* altref_buffer_highbd_ptr[MAX_PLANES] = {NULL};
            // Prep 8bit source if 8bit content or using 8bit for subpel
            if (!is_highbd || ctx->tf_ctrls.use_8bit_subpel) {
                src_center_ptr[PLANE_Y] = src_center_ptr_start[PLANE_Y] + blk_y_src_offset;
                if (ctx->tf_chroma) {
                    src_center_ptr[PLANE_U] = src_center_ptr_start[PLANE_U] + blk_ch_src_offset;
                    src_center_ptr[PLANE_V] = src_center_ptr_start[PLANE_V] + blk_ch_src_offset;
                }
            }

            if (is_highbd) {
                altref_buffer_highbd_ptr[PLANE_Y] = altref_buffer_highbd_start[PLANE_Y] + blk_y_src_offset;
                if (ctx->tf_chroma) {
                    altref_buffer_highbd_ptr[PLANE_U] = altref_buffer_highbd_start[PLANE_U] + blk_ch_src_offset;
                    altref_buffer_highbd_ptr[PLANE_V] = altref_buffer_highbd_start[PLANE_V] + blk_ch_src_offset;
                }
            }

            if (!is_highbd) {
                apply_filtering_central(
                    ctx, input_picture_ptr_central, src_center_ptr, accum, count, TF_BW, TF_BH, ss_x, ss_y);
            }
#if CONFIG_ENABLE_HIGH_BIT_DEPTH
            else {
                apply_filtering_central_highbd(
                    ctx, input_picture_ptr_central, altref_buffer_highbd_ptr, accum, count, TF_BW, TF_BH, ss_x, ss_y);
            }
#endif

            // for every frame to filter
            for (int frame_index = 0;
                 frame_index < (centre_pcs->past_altref_nframes + centre_pcs->future_altref_nframes + 1);
                 frame_index++) {
                // ------------
                // Step 1: motion estimation + compensation
                // ------------
                me_context_ptr->me_ctx->tf_frame_index  = frame_index;
                me_context_ptr->me_ctx->tf_index_center = index_center;
                // if frame to process is the center frame
                if (frame_index != index_center) {
                    // Initialize ME context
                    create_me_context_and_picture_control(me_context_ptr,
                                                          pcs_list[frame_index],
                                                          pcs_list[index_center],
                                                          input_picture_ptr_central,
                                                          blk_row,
                                                          blk_col);
                    ctx->num_of_list_to_search       = 1;
                    ctx->num_of_ref_pic_to_search[0] = 1;
                    ctx->num_of_ref_pic_to_search[1] = 0;
                    ctx->temporal_layer_index        = centre_pcs->temporal_layer_index;
                    ctx->is_ref                      = centre_pcs->is_ref;

                    EbPaReferenceObject* ref_object                  = (EbPaReferenceObject*)ctx->alt_ref_reference_ptr;
                    ctx->me_ds_ref_array[0][0].picture_ptr           = ref_object->input_padded_pic;
                    ctx->me_ds_ref_array[0][0].sixteenth_picture_ptr = ref_object->sixteenth_downsampled_picture_ptr;
                    ctx->me_ds_ref_array[0][0].quarter_picture_ptr   = ref_object->quarter_downsampled_picture_ptr;
                    ctx->me_ds_ref_array[0][0].picture_number        = ref_object->picture_number;
                    ctx->tf_me_exit_th                               = centre_pcs->tf_ctrls.me_exit_th;
                    ctx->tf_use_pred_64x64_only_th                   = centre_pcs->tf_ctrls.use_pred_64x64_only_th;
                    ctx->tf_subpel_early_exit_th                     = centre_pcs->tf_ctrls.subpel_early_exit_th;
                    ctx->search_results[0][0].hme_sc_x               = 0;
                    ctx->search_results[0][0].hme_sc_y               = 0;

                    ctx->tf_64x64_mv_x = 0;
                    ctx->tf_64x64_mv_y = 0;

                    tf_64x64_inter_prediction(centre_pcs,
                                              ctx,
                                              pcs_list[frame_index],
                                              list_input_picture_ptr[frame_index],
                                              pred,
                                              pred_16bit,
                                              (uint32_t)blk_col * TF_BW,
                                              (uint32_t)blk_row * TF_BH,
                                              ss_x,
                                              encoder_bit_depth);

                    ctx->tf_32x32_mv_x[0] = ctx->tf_64x64_mv_x;
                    ctx->tf_32x32_mv_y[0] = ctx->tf_64x64_mv_y;

                    ctx->tf_32x32_mv_x[1] = ctx->tf_64x64_mv_x;
                    ctx->tf_32x32_mv_y[1] = ctx->tf_64x64_mv_y;

                    ctx->tf_32x32_mv_x[2] = ctx->tf_64x64_mv_x;
                    ctx->tf_32x32_mv_y[2] = ctx->tf_64x64_mv_y;

                    ctx->tf_32x32_mv_x[3] = ctx->tf_64x64_mv_x;
                    ctx->tf_32x32_mv_y[3] = ctx->tf_64x64_mv_y;

                    ctx->tf_32x32_block_split_flag[0] = 0;
                    ctx->tf_32x32_block_split_flag[1] = 0;
                    ctx->tf_32x32_block_split_flag[2] = 0;
                    ctx->tf_32x32_block_split_flag[3] = 0;

                    // Update the 32x32 block-error
                    for (int block_row = 0; block_row < 2; block_row++) {
                        for (int block_col = 0; block_col < 2; block_col++) {
                            uint32_t bsize = 32;
                            uint64_t distortion;
                            ctx->idx_32x32 = block_col + (block_row << 1);

                            if (!is_highbd) {
                                uint8_t* pred_y_ptr = pred[PLANE_Y] + bsize * block_row * stride_pred[PLANE_Y] +
                                    bsize * block_col;
                                uint8_t* src_y_ptr = src_center_ptr[PLANE_Y] + bsize * block_row * stride[PLANE_Y] +
                                    bsize * block_col;

                                if (centre_pcs->scs->static_config.enable_daala_filtering >= 2) {
                                    const uint32_t qindex = centre_pcs->frm_hdr.quantization_params.base_q_idx;
                                    distortion = svt_spatial_full_distortion_daala_kernel(
                                        src_y_ptr, 0, stride[PLANE_Y] << centre_pcs->tf_ctrls.sub_sampling_shift,
                                        pred_y_ptr, 0, stride_pred[PLANE_Y] << centre_pcs->tf_ctrls.sub_sampling_shift,
                                        bsize, bsize >> centre_pcs->tf_ctrls.sub_sampling_shift,
                                        EB_EIGHT_BIT, qindex, 1)
                                        << centre_pcs->tf_ctrls.sub_sampling_shift;
                                } else {
                                    const AomVarianceFnPtr* fn_ptr = centre_pcs->tf_ctrls.sub_sampling_shift
                                        ? &svt_aom_mefn_ptr[BLOCK_32X16]
                                        : &svt_aom_mefn_ptr[BLOCK_32X32];
                                    unsigned int            sse;
                                    distortion = fn_ptr->vf(pred_y_ptr,
                                                            stride_pred[PLANE_Y] << centre_pcs->tf_ctrls.sub_sampling_shift,
                                                            src_y_ptr,
                                                            stride[PLANE_Y] << centre_pcs->tf_ctrls.sub_sampling_shift,
                                                            &sse)
                                        << centre_pcs->tf_ctrls.sub_sampling_shift;
                                }
                            } else {
                                uint16_t* pred_y_ptr = pred_16bit[PLANE_Y] + bsize * block_row * stride_pred[PLANE_Y] +
                                    bsize * block_col;
                                uint16_t* src_y_ptr = altref_buffer_highbd_ptr[PLANE_Y] +
                                    bsize * block_row * stride[PLANE_Y] + bsize * block_col;

                                if (centre_pcs->scs->static_config.enable_daala_filtering >= 2) {
                                    const uint32_t qindex = centre_pcs->frm_hdr.quantization_params.base_q_idx;
                                    distortion = svt_spatial_full_distortion_daala_kernel(
                                        (uint8_t*)src_y_ptr, 0, stride[PLANE_Y] << centre_pcs->tf_ctrls.sub_sampling_shift,
                                        (uint8_t*)pred_y_ptr, 0, stride_pred[PLANE_Y] << centre_pcs->tf_ctrls.sub_sampling_shift,
                                        bsize, bsize >> centre_pcs->tf_ctrls.sub_sampling_shift,
                                        EB_TEN_BIT, qindex, 1)
                                        << centre_pcs->tf_ctrls.sub_sampling_shift;
                                    distortion <<= 4;
                                } else {
                                    const AomVarianceFnPtr* fn_ptr = centre_pcs->tf_ctrls.sub_sampling_shift
                                        ? &svt_aom_mefn_ptr[BLOCK_32X16]
                                        : &svt_aom_mefn_ptr[BLOCK_32X32];

                                    unsigned int sse;

                                    distortion = fn_ptr->vf_hbd_10(
                                                     CONVERT_TO_BYTEPTR(pred_y_ptr),
                                                     stride_pred[PLANE_Y] << centre_pcs->tf_ctrls.sub_sampling_shift,
                                                     CONVERT_TO_BYTEPTR(src_y_ptr),
                                                     stride[PLANE_Y] << centre_pcs->tf_ctrls.sub_sampling_shift,
                                                     &sse)
                                        << centre_pcs->tf_ctrls.sub_sampling_shift;
                                }
                            }
                            ctx->tf_32x32_block_error[ctx->idx_32x32] = distortion;
                        }
                    }

                    for (int block_row = 0; block_row < 2; block_row++) {
                        for (int block_col = 0; block_col < 2; block_col++) {
                            ctx->tf_block_col = block_col;
                            ctx->tf_block_row = block_row;

                            apply_filtering_block_plane_wise(ctx,
                                                             block_row,
                                                             block_col,
                                                             src_center_ptr,
                                                             altref_buffer_highbd_ptr,
                                                             pred,
                                                             pred_16bit,
                                                             accum,
                                                             count,
                                                             stride,
                                                             stride_pred,
                                                             TF_BW >> 1,
                                                             TF_BH >> 1,
                                                             ss_x,
                                                             ss_y,
                                                             encoder_bit_depth);
                        }
                    }
                }
            }

            // Normalize filter output to produce temporally filtered frame
            get_final_filtered_pixels(ctx,
                                      src_center_ptr_start,
                                      altref_buffer_highbd_start,
                                      accum,
                                      count,
                                      stride,
                                      blk_y_src_offset,
                                      blk_ch_src_offset,
                                      blk_width_ch,
                                      blk_height_ch,
                                      is_highbd);
        }
    }
    // Prep 8bit source if 8bit content or using 8bit for subpel
    if (!is_highbd || ctx->tf_ctrls.use_8bit_subpel) {
        EB_FREE_ALIGNED_ARRAY(predictor);
    }

    if (is_highbd) {
        EB_FREE_ALIGNED_ARRAY(predictor_16bit);
    }
    return EB_ErrorNone;
}

// This is an adaptation of the mehtod in the following paper:
// Shen-Chuan Tai, Shih-Ming Yang, "A fast method for image noise
// estimation using Laplacian operator and adaptive edge detection,"
// Proc. 3rd International Symposium on Communications, Control and
// Signal Processing, 2008, St Julians, Malta.
// Return noise estimate, or -1.0 if there was a failure
// function from libaom
// Standard bit depht input (=8 bits) to estimate the noise, I don't think there needs to be two methods for this
// Operates on the Y component only
int32_t svt_estimate_noise_fp16_c(const uint8_t* src, uint16_t width, uint16_t height, uint16_t y_stride) {
    int64_t sum = 0;
    int64_t num = 0;

    for (int i = 1; i < height - 1; ++i) {
        for (int j = 1; j < width - 1; ++j) {
            const int k = i * y_stride + j;
            // Sobel gradients
            const int g_x = (src[k - y_stride - 1] - src[k - y_stride + 1]) +
                (src[k + y_stride - 1] - src[k + y_stride + 1]) + 2 * (src[k - 1] - src[k + 1]);
            const int g_y = (src[k - y_stride - 1] - src[k + y_stride - 1]) +
                (src[k - y_stride + 1] - src[k + y_stride + 1]) + 2 * (src[k - y_stride] - src[k + y_stride]);
            const int ga = abs(g_x) + abs(g_y);
            if (ga < EDGE_THRESHOLD) { // Do not consider edge pixels to estimate the noise
                // Find Laplacian
                const int v = 4 * src[k] - 2 * (src[k - 1] + src[k + 1] + src[k - y_stride] + src[k + y_stride]) +
                    (src[k - y_stride - 1] + src[k - y_stride + 1] + src[k + y_stride - 1] + src[k + y_stride + 1]);
                sum += abs(v);
                ++num;
            }
        }
    }
    // If very few smooth pels, return -1 since the estimate is unreliable
    if (num < SMOOTH_THRESHOLD) {
        return -65536 /*-1:fp16*/;
    }

    FP_ASSERT((((int64_t)sum * SQRT_PI_BY_2_FP16) / (6 * num)) < ((int64_t)1 << 31));
    return (int32_t)((sum * SQRT_PI_BY_2_FP16) / (6 * num));
}

#if CONFIG_ENABLE_HIGH_BIT_DEPTH
// Noise estimation for highbd
int32_t svt_estimate_noise_highbd_fp16_c(const uint16_t* src, int width, int height, int stride, int bd) {
    int64_t sum = 0;
    int64_t num = 0;

    for (int i = 1; i < height - 1; ++i) {
        for (int j = 1; j < width - 1; ++j) {
            const int k = i * stride + j;
            // Sobel gradients
            const int g_x = (src[k - stride - 1] - src[k - stride + 1]) + (src[k + stride - 1] - src[k + stride + 1]) +
                2 * (src[k - 1] - src[k + 1]);
            const int g_y = (src[k - stride - 1] - src[k + stride - 1]) + (src[k - stride + 1] - src[k + stride + 1]) +
                2 * (src[k - stride] - src[k + stride]);
            const int ga = ROUND_POWER_OF_TWO(abs(g_x) + abs(g_y),
                                              bd - 8); // divide by 2^2 and round up
            if (ga < EDGE_THRESHOLD) { // Do not consider edge pixels to estimate the noise
                // Find Laplacian
                const int v = 4 * src[k] - 2 * (src[k - 1] + src[k + 1] + src[k - stride] + src[k + stride]) +
                    (src[k - stride - 1] + src[k - stride + 1] + src[k + stride - 1] + src[k + stride + 1]);
                sum += ROUND_POWER_OF_TWO(abs(v), bd - 8);
                ++num;
            }
        }
    }
    // If very few smooth pels, return -1 since the estimate is unreliable
    if (num < SMOOTH_THRESHOLD) {
        return -65536 /*-1:fp16*/;
    }

    FP_ASSERT((((int64_t)sum * SQRT_PI_BY_2_FP16) / (6 * num)) < ((int64_t)1 << 31));
    return (int32_t)((sum * SQRT_PI_BY_2_FP16) / (6 * num));
}
#endif

uint32_t svt_vmaf_compute_avg_mad_c(const uint8_t* src, int width, int height, int stride) {
    uint64_t total_activity = 0;
    int      block_count    = 0;
    for (int by = 0; by + 8 <= height; by += 8) {
        for (int bx = 0; bx + 8 <= width; bx += 8) {
            uint32_t sum = 0;
            for (int r = 0; r < 8; r++) {
                for (int c = 0; c < 8; c++) {
                    sum += src[(by + r) * stride + (bx + c)];
                }
            }
            uint32_t mean = sum >> 6;
            uint32_t mad  = 0;
            for (int r = 0; r < 8; r++) {
                for (int c = 0; c < 8; c++) {
                    mad += (uint32_t)abs((int)src[(by + r) * stride + (bx + c)] - (int)mean);
                }
            }
            total_activity += mad;
            block_count++;
        }
    }
    if (block_count == 0) {
        return 0;
    }
    return (uint32_t)(total_activity / ((uint64_t)block_count * 64));
}

void svt_vmaf_apply_unsharp_row_c(const uint8_t* src, const uint8_t* blur, uint8_t* dst, int width, int amount,
                                  int32_t max_delta) {
    for (int j = 0; j < width; j++) {
        int32_t detail = (int32_t)src[j] - (int32_t)blur[j];
        detail         = detail > max_delta ? max_delta : detail < -max_delta ? -max_delta : detail;
        int32_t result = (int32_t)src[j] + ((detail * amount) >> 15);
        dst[j]         = (uint8_t)(result < 0 ? 0 : result > 255 ? 255 : result);
    }
}

void svt_vmaf_vpass_row_c(const int16_t* r0, const int16_t* r1, const int16_t* r2, const int16_t* r3, const int16_t* r4,
                          uint8_t* blur_row, int width, int steps_x) {
    const int blur_start = 2 * steps_x;
    for (int x = 0; x < width; x++) {
        const int j = x + blur_start;
        uint32_t  v = (uint32_t)r0[j] + (uint32_t)r4[j] + 4u * ((uint32_t)r1[j] + (uint32_t)r3[j]) +
            6u * (uint32_t)r2[j];
        blur_row[x] = (uint8_t)((v + 128u) >> 8);
    }
}

float svt_vmaf_compute_gradient_coherence_c(const uint8_t* src, int width, int height, int stride) {
    double weighted_coh = 0.0;
    double weight_sum   = 0.0;
    for (int by = 1; by < height - 1; by += 16) {
        for (int bx = 1; bx < width - 1; bx += 16) {
            int64_t sum_xx = 0, sum_yy = 0, sum_xy = 0;
            int     y_end = (by + 16 < height - 1) ? by + 16 : height - 1;
            int     x_end = (bx + 16 < width - 1) ? bx + 16 : width - 1;
            for (int y = by; y < y_end; y++) {
                const uint8_t* row  = src + y * stride;
                const uint8_t* up   = src + (y - 1) * stride;
                const uint8_t* down = src + (y + 1) * stride;
                for (int x = bx; x < x_end; x++) {
                    int32_t grad_x = (int32_t)row[x + 1] - (int32_t)row[x - 1];
                    int32_t grad_y = (int32_t)down[x] - (int32_t)up[x];
                    sum_xx += (int64_t)grad_x * grad_x;
                    sum_yy += (int64_t)grad_y * grad_y;
                    sum_xy += (int64_t)grad_x * grad_y;
                }
            }
            double xx = (double)sum_xx;
            double yy = (double)sum_yy;
            double xy = (double)sum_xy;
            weighted_coh += (double)sqrtf((float)((xx - yy) * (xx - yy) + 4.0 * xy * xy));
            weight_sum += xx + yy;
        }
    }
    if (weight_sum <= 0.0) {
        return 1.0f;
    }
    return (float)(weighted_coh / weight_sum);
}

uint32_t svt_vmaf_count_detail_le_c(const uint8_t* src, const uint8_t* blur, int width, int height, int src_stride,
                                    int thresh) {
    uint32_t match_count = 0;
    for (int y = 0; y < height; y++) {
        const uint8_t* src_row  = src + (size_t)y * src_stride;
        const uint8_t* blur_row = blur + (size_t)y * width;
        for (int x = 0; x < width; x++) {
            int32_t detail = abs((int32_t)src_row[x] - (int32_t)blur_row[x]);
            if (detail <= thresh) {
                match_count++;
            }
        }
    }
    return match_count;
}

void svt_vmaf_hpass_row_c(const uint8_t* src_row, int width, int16_t* h_row) {
    const int steps_x  = 2;
    uint32_t  h_acc[4] = {0};
    for (int x = -steps_x; x < width + steps_x; x++) {
        uint32_t tmp1 = x <= 0 ? src_row[0] : x >= width ? src_row[width - 1] : (uint32_t)src_row[x];
        for (int s = 0; s < steps_x * 2; s += 2) {
            uint32_t tmp2 = h_acc[s] + tmp1;
            h_acc[s]      = tmp1;
            tmp1          = h_acc[s + 1] + tmp2;
            h_acc[s + 1]  = tmp2;
        }
        h_row[x + steps_x] = (int16_t)tmp1;
    }
}

void pad_and_decimate_filtered_pic(PictureParentControlSet* centre_pcs) {
    // reference structures (padded pictures + downsampled versions)
    SequenceControlSet*  scs        = centre_pcs->scs;
    EbPaReferenceObject* src_object = (EbPaReferenceObject*)centre_pcs->pa_ref_pic_wrapper->object_ptr;
    EbPictureBufferDesc* input_pic  = centre_pcs->enhanced_pic;

    // Refine the non-8 padding
    if (((input_pic->width - scs->pad_right) % 8 != 0) || ((input_pic->height - scs->pad_bottom) % 8 != 0)) {
        svt_aom_pad_picture_to_multiple_of_min_blk_size_dimensions(scs, input_pic);
    }

    //Generate padding first, then copy
    svt_aom_generate_padding(input_pic->y_buffer,
                             input_pic->y_stride,
                             input_pic->width,
                             input_pic->height,
                             input_pic->border,
                             input_pic->border);
    // Padding chroma after altref
    if (centre_pcs->tf_ctrls.chroma_lvl) {
        svt_aom_generate_padding(input_pic->u_buffer,
                                 input_pic->u_stride,
                                 input_pic->width >> scs->subsampling_x,
                                 input_pic->height >> scs->subsampling_y,
                                 input_pic->border >> scs->subsampling_x,
                                 input_pic->border >> scs->subsampling_y);
        svt_aom_generate_padding(input_pic->v_buffer,
                                 input_pic->v_stride,
                                 input_pic->width >> scs->subsampling_x,
                                 input_pic->height >> scs->subsampling_y,
                                 input_pic->border >> scs->subsampling_x,
                                 input_pic->border >> scs->subsampling_y);
    }

    // 1/4 & 1/16 input picture downsampling
    svt_aom_downsample_filtering_input_picture(centre_pcs,
                                               input_pic,
                                               src_object->quarter_downsampled_picture_ptr,
                                               src_object->sixteenth_downsampled_picture_ptr);
}

static EbErrorType save_src_pic_buffers(PictureParentControlSet* centre_pcs) {
    // save buffer from full size frame enhanced_unscaled_pic
    EbPictureBufferDesc* src_pic_ptr = centre_pcs->enhanced_unscaled_pic;

    EbPictureBufferDescInitData input_pic_buf_desc_init_data;
    EbSvtAv1EncConfiguration*   config   = &centre_pcs->scs->static_config;
    uint8_t                     is_16bit = SVT_EFFECTIVE_BIT_DEPTH(config->encoder_bit_depth) > 8 ? 1 : 0;

    const uint8_t ss_x = (config->encoder_color_format == EB_YUV444) ? 0 : 1;
    const uint8_t ss_y = (config->encoder_color_format >= EB_YUV422) ? 0 : 1;

    input_pic_buf_desc_init_data.max_width  = src_pic_ptr->width;
    input_pic_buf_desc_init_data.max_height = src_pic_ptr->height;

    input_pic_buf_desc_init_data.bit_depth    = (EbBitDepth)config->encoder_bit_depth;
    input_pic_buf_desc_init_data.color_format = (EbColorFormat)config->encoder_color_format;
    input_pic_buf_desc_init_data.border       = 0;
    input_pic_buf_desc_init_data.split_mode   = is_16bit ? true : false;

    input_pic_buf_desc_init_data.buffer_enable_mask = PICTURE_BUFFER_DESC_FULL_MASK;
    input_pic_buf_desc_init_data.is_16bit_pipeline  = 0;

    // Enhanced Picture Buffer
    EB_NEW(centre_pcs->saved_src_pic, svt_picture_buffer_desc_ctor, (EbPtr)&input_pic_buf_desc_init_data);

    // Copy the picture data
    // Y
    uint32_t height_y = src_pic_ptr->height;
    uint32_t width_y  = src_pic_ptr->width;
    svt_av1_copy_wxh_8bit(src_pic_ptr->y_buffer,
                          src_pic_ptr->y_stride,
                          centre_pcs->saved_src_pic->y_buffer,
                          centre_pcs->saved_src_pic->y_stride,
                          height_y,
                          width_y);

    uint32_t height_uv = height_y >> ss_y;
    uint32_t width_uv  = width_y >> ss_x;
    // U
    svt_av1_copy_wxh_8bit(src_pic_ptr->u_buffer,
                          src_pic_ptr->u_stride,
                          centre_pcs->saved_src_pic->u_buffer,
                          centre_pcs->saved_src_pic->u_stride,
                          height_uv,
                          width_uv);

    // V
    svt_av1_copy_wxh_8bit(src_pic_ptr->v_buffer,
                          src_pic_ptr->v_stride,
                          centre_pcs->saved_src_pic->v_buffer,
                          centre_pcs->saved_src_pic->v_stride,
                          height_uv,
                          width_uv);

    // if highbd, copy bit inc buffers
    if (is_16bit) {
        // Y
        svt_c_unpack_compressed_10bit(centre_pcs->enhanced_pic->y_buffer_bit_inc,
                                      centre_pcs->enhanced_pic->y_stride_bit_inc / 4,
                                      centre_pcs->saved_src_pic->y_buffer_bit_inc,
                                      centre_pcs->saved_src_pic->y_stride_bit_inc,
                                      width_y,
                                      height_y);

        // U
        svt_c_unpack_compressed_10bit(centre_pcs->enhanced_pic->u_buffer_bit_inc,
                                      centre_pcs->enhanced_pic->u_stride_bit_inc / 4,
                                      centre_pcs->saved_src_pic->u_buffer_bit_inc,
                                      centre_pcs->saved_src_pic->u_stride_bit_inc,
                                      width_uv,
                                      height_uv);

        // V
        svt_c_unpack_compressed_10bit(centre_pcs->enhanced_pic->v_buffer_bit_inc,
                                      centre_pcs->enhanced_pic->v_stride_bit_inc / 4,
                                      centre_pcs->saved_src_pic->v_buffer_bit_inc,
                                      centre_pcs->saved_src_pic->v_stride_bit_inc,
                                      width_uv,
                                      height_uv);
    }

    return EB_ErrorNone;
}

static EbErrorType save_y_src_pic_buffers(PictureParentControlSet* centre_pcs) {
    // save buffer from full size frame enhanced_unscaled_pic
    EbPictureBufferDesc* src_pic_ptr = centre_pcs->enhanced_unscaled_pic;
    assert(src_pic_ptr != NULL);

    EbPictureBufferDescInitData input_pic_buf_desc_init_data;
    EbSvtAv1EncConfiguration*   config   = &centre_pcs->scs->static_config;
    uint8_t                     is_16bit = SVT_EFFECTIVE_BIT_DEPTH(config->encoder_bit_depth) > 8 ? 1 : 0;

    input_pic_buf_desc_init_data.max_width  = src_pic_ptr->width;
    input_pic_buf_desc_init_data.max_height = src_pic_ptr->height;

    input_pic_buf_desc_init_data.bit_depth    = (EbBitDepth)config->encoder_bit_depth;
    input_pic_buf_desc_init_data.color_format = (EbColorFormat)config->encoder_color_format;
    input_pic_buf_desc_init_data.border       = 0;
    input_pic_buf_desc_init_data.split_mode   = is_16bit ? true : false;

    input_pic_buf_desc_init_data.buffer_enable_mask = PICTURE_BUFFER_DESC_LUMA_MASK;
    input_pic_buf_desc_init_data.is_16bit_pipeline  = 0;

    // Enhanced Picture Buffer
    EB_NEW(centre_pcs->saved_src_pic, svt_picture_buffer_desc_ctor, (EbPtr)&input_pic_buf_desc_init_data);

    // Copy the picture data
    // Y
    uint32_t height_y = src_pic_ptr->height;
    uint32_t width_y  = src_pic_ptr->width;
    svt_av1_copy_wxh_8bit(src_pic_ptr->y_buffer,
                          src_pic_ptr->y_stride,
                          centre_pcs->saved_src_pic->y_buffer,
                          centre_pcs->saved_src_pic->y_stride,
                          height_y,
                          width_y);

    // if highbd, copy bit inc buffers
    if (is_16bit) {
        // Y
        svt_c_unpack_compressed_10bit(centre_pcs->enhanced_pic->y_buffer_bit_inc,
                                      centre_pcs->enhanced_pic->y_stride_bit_inc / 4,
                                      centre_pcs->saved_src_pic->y_buffer_bit_inc,
                                      centre_pcs->saved_src_pic->y_stride_bit_inc,
                                      width_y,
                                      height_y);
    }

    return EB_ErrorNone;
}

static uint32_t filt_unfilt_dist(PictureParentControlSet* ppcs, EbPictureBufferDesc* filt,
                                 EbPictureBufferDesc* unfilt) {
    uint32_t pic_width_in_b64  = (ppcs->aligned_width + ppcs->scs->b64_size - 1) / ppcs->scs->b64_size;
    uint32_t pic_height_in_b64 = (ppcs->aligned_height + ppcs->scs->b64_size - 1) / ppcs->scs->b64_size;

    uint32_t dist = 0;
    for (uint32_t y_b64_idx = 0; y_b64_idx < pic_height_in_b64; ++y_b64_idx) {
        for (uint32_t x_b64_idx = 0; x_b64_idx < pic_width_in_b64; ++x_b64_idx) {
            uint32_t b64_origin_x = x_b64_idx * 64;
            uint32_t b64_origin_y = y_b64_idx * 64;

            uint32_t filt_offset   = b64_origin_y * filt->y_stride + b64_origin_x;
            uint32_t unfilt_offset = b64_origin_y * unfilt->y_stride + b64_origin_x;

            uint32_t b64_width  = MIN(ppcs->scs->b64_size, ppcs->aligned_width - b64_origin_x);
            uint32_t b64_height = MIN(ppcs->scs->b64_size, ppcs->aligned_height - b64_origin_y);
            dist += (uint32_t)(svt_spatial_full_distortion_kernel(filt->y_buffer,
                                                                  filt_offset,
                                                                  filt->y_stride,
                                                                  unfilt->y_buffer,
                                                                  unfilt_offset,
                                                                  unfilt->y_stride,
                                                                  b64_width,
                                                                  b64_height));
        }
    }
    return (dist / (pic_width_in_b64 * pic_height_in_b64));
}

EbErrorType svt_av1_init_temporal_filtering(PictureParentControlSet** pcs_list, PictureParentControlSet* centre_pcs,
                                            MotionEstimationContext_t* me_context_ptr, int32_t segment_index) {
    uint8_t              index_center;
    EbPictureBufferDesc* central_picture_ptr;
    me_context_ptr->me_ctx->tf_ctrls = centre_pcs->tf_ctrls;

    bool high_chroma_noise_lvl = (centre_pcs->noise_levels_log1p_fp16[0] < centre_pcs->noise_levels_log1p_fp16[1] ||
                                  centre_pcs->noise_levels_log1p_fp16[0] < centre_pcs->noise_levels_log1p_fp16[2])
        ? true
        : false;
    me_context_ptr->me_ctx->tf_chroma = centre_pcs->tf_ctrls.chroma_lvl == 1 ? 1
        : centre_pcs->tf_ctrls.chroma_lvl == 2 && high_chroma_noise_lvl      ? 1
                                                                             : 0;

    me_context_ptr->me_ctx->tf_tot_horz_blks = me_context_ptr->me_ctx->tf_tot_vert_blks = 0;
    // index of the central source frame
    index_center = centre_pcs->past_altref_nframes;

    // if this assertion does not fail (as I think it should not, then remove centre_pcs from the input parameters of init_temporal_filtering())
    assert(pcs_list[index_center] == centre_pcs);

    // source central frame picture buffer
    central_picture_ptr = centre_pcs->enhanced_pic;

    uint32_t encoder_bit_depth = centre_pcs->scs->static_config.encoder_bit_depth;
    bool     is_highbd         = (SVT_EFFECTIVE_BIT_DEPTH(encoder_bit_depth) == 8) ? (uint8_t)false : (uint8_t)true;

    // chroma subsampling
    uint32_t ss_x                    = centre_pcs->scs->subsampling_x;
    uint32_t ss_y                    = centre_pcs->scs->subsampling_y;
    int32_t* noise_levels_log1p_fp16 = &(centre_pcs->noise_levels_log1p_fp16[0]);

    //only one performs any picture based prep
    svt_block_on_mutex(centre_pcs->temp_filt_mutex);
    if (centre_pcs->temp_filt_prep_done == 0) {
        centre_pcs->temp_filt_prep_done = 1;
        centre_pcs->tf_chroma_grids     = NULL;
        if (centre_pcs->scs->static_config.pred_structure != LOW_DELAY) {
            const EbPictureBufferDesc* pic      = centre_pcs->enhanced_unscaled_pic;
            const int                  cols     = (pic->width + TF_BW - 1) / TF_BW;
            const int                  rows     = (pic->height + TF_BH - 1) / TF_BH;
            const int                  refs     = index_center + centre_pcs->future_altref_nframes + 1;
            const bool                 disabled = centre_pcs->scs->static_config.enable_tf == 1 &&
                svt_aom_get_frame_update_type(centre_pcs) == SVT_AV1_KF_UPDATE &&
                !centre_pcs->scs->static_config.kf_tf_strength;
            if (cols * rows > 1 && refs > 1 && !disabled) {
                EB_CALLOC_ARRAY_NO_CHECK(
                    centre_pcs->tf_chroma_grids,
                    (size_t)cols * rows * (me_context_ptr->me_ctx->tf_chroma ? MAX_PLANES : 1) * refs);
            }
        }
        // Pad chroma reference samples - once only per picture
        for (int i = 0; i < (centre_pcs->past_altref_nframes + centre_pcs->future_altref_nframes + 1); i++) {
            EbPictureBufferDesc* pic_ptr_ref = pcs_list[i]->enhanced_pic;
            //10bit: for all the reference pictures do the packing once at the beggining.
            if (is_highbd && i != centre_pcs->past_altref_nframes) {
                EB_MALLOC_ARRAY(pcs_list[i]->altref_buffer_highbd[PLANE_Y], central_picture_ptr->luma_size);
                if (centre_pcs->tf_ctrls.chroma_lvl) {
                    EB_MALLOC_ARRAY(pcs_list[i]->altref_buffer_highbd[PLANE_U], central_picture_ptr->chroma_size);
                    EB_MALLOC_ARRAY(pcs_list[i]->altref_buffer_highbd[PLANE_V], central_picture_ptr->chroma_size);
                }
                // pack byte buffers to 16 bit buffer
                svt_aom_pack_highbd_pic(pic_ptr_ref, pcs_list[i]->altref_buffer_highbd, ss_x, ss_y);
            }
        }

        centre_pcs->do_tf = true; // set temporal filtering flag ON for current picture

        // save original source picture (to be replaced by the temporally filtered pic)
        // if PSNR or SSIM computation needed or if superres recode is enabled
        SUPERRES_MODE             superres_mode           = centre_pcs->scs->static_config.superres_mode;
        SUPERRES_AUTO_SEARCH_TYPE search_type             = centre_pcs->scs->static_config.superres_auto_search_type;
        uint32_t                  frame_update_type       = svt_aom_get_frame_update_type(centre_pcs);
        bool                      superres_recode_enabled = (superres_mode == SUPERRES_AUTO) &&
            ((search_type == SUPERRES_AUTO_DUAL) || (search_type == SUPERRES_AUTO_ALL)) // auto-dual or auto-all
            && ((frame_update_type == SVT_AV1_KF_UPDATE) ||
                (frame_update_type == SVT_AV1_ARF_UPDATE)); // recode only applies to key and arf
        if ((centre_pcs->compute_psnr || centre_pcs->compute_ssim) || superres_recode_enabled) {
            save_src_pic_buffers(centre_pcs);
        } else if (centre_pcs->slice_type == I_SLICE) {
            save_y_src_pic_buffers(centre_pcs);
        }
    }
    svt_release_mutex(centre_pcs->temp_filt_mutex);
    me_context_ptr->me_ctx->tf_mv_dist_th = CLIP3(
        64, 450, (int)((int)MIN(centre_pcs->aligned_height, centre_pcs->aligned_width) - 150));
    // index of the central source frame
    // index_center = centre_pcs->past_altref_nframes;
    // populate source frames picture buffer list
    EbPictureBufferDesc* list_input_picture_ptr[ALTREF_MAX_NFRAMES] = {NULL};
    for (int i = 0; i < (centre_pcs->past_altref_nframes + centre_pcs->future_altref_nframes + 1); i++) {
        list_input_picture_ptr[i] = pcs_list[i]->enhanced_unscaled_pic;
    }

    if (centre_pcs->scs->static_config.pred_structure == LOW_DELAY) {
        produce_temporally_filtered_pic_ld(pcs_list,
                                           list_input_picture_ptr,
                                           index_center,
                                           me_context_ptr,
                                           noise_levels_log1p_fp16,
                                           segment_index,
                                           is_highbd);
    } else {
        produce_temporally_filtered_pic(pcs_list,
                                        list_input_picture_ptr,
                                        index_center,
                                        me_context_ptr,
                                        noise_levels_log1p_fp16,
                                        segment_index,
                                        is_highbd);
    }

    svt_block_on_mutex(centre_pcs->temp_filt_mutex);
    centre_pcs->temp_filt_seg_acc++;

    centre_pcs->tf_tot_horz_blks += me_context_ptr->me_ctx->tf_tot_horz_blks;
    centre_pcs->tf_tot_vert_blks += me_context_ptr->me_ctx->tf_tot_vert_blks;

    if (centre_pcs->temp_filt_seg_acc == centre_pcs->tf_segments_total_count) {
        if (centre_pcs->tf_chroma_grids) {
            tf_finish_edges(centre_pcs,
                            list_input_picture_ptr[index_center],
                            ss_x,
                            is_highbd,
                            me_context_ptr->me_ctx->tf_chroma ? MAX_PLANES : 1);
            if (svt_aom_get_frame_update_type(centre_pcs) == SVT_AV1_KF_UPDATE && centre_pcs->saved_src_pic) {
                EbPictureBufferDesc* pic = list_input_picture_ptr[index_center];
                uint16_t*            hbd = is_highbd
                               ? centre_pcs->altref_buffer_highbd[PLANE_Y] + pic->border * (pic->y_stride + 1)
                               : NULL;
                tf_match_key_edges(centre_pcs->saved_src_pic, pic, hbd, true);
                tf_match_key_edges(centre_pcs->saved_src_pic, pic, hbd, false);
                if (noise_levels_log1p_fp16[PLANE_Y] < TF_TEXTURE_NOISE_LIMIT) {
                    tf_apply_texture(centre_pcs,
                                     centre_pcs->saved_src_pic,
                                     pic,
                                     hbd,
                                     me_context_ptr->me_ctx->tf_chroma ? MAX_PLANES : 1);
                }
            }
            EB_FREE_ARRAY(centre_pcs->tf_chroma_grids);
        }
#if DEBUG_TF
        if (!is_highbd) {
            save_YUV_to_file("filtered_picture.yuv",
                             central_picture_ptr->y_buffer,
                             central_picture_ptr->u_buffer,
                             central_picture_ptr->v_buffer,
                             central_picture_ptr->width,
                             central_picture_ptr->height,
                             central_picture_ptr->y_stride,
                             central_picture_ptr->u_stride,
                             central_picture_ptr->v_stride,
                             central_picture_ptr->org_y,
                             central_picture_ptr->org_x,
                             ss_x,
                             ss_y);
        } else {
            save_YUV_to_file_highbd("filtered_picture.yuv",
                                    centre_pcs->altref_buffer_highbd[PLANE_Y],
                                    centre_pcs->altref_buffer_highbd[PLANE_U],
                                    centre_pcs->altref_buffer_highbd[PLANE_V],
                                    central_picture_ptr->width,
                                    central_picture_ptr->height,
                                    central_picture_ptr->y_stride,
                                    central_picture_ptr->u_stride,
                                    central_picture_ptr->u_stride,
                                    central_picture_ptr->org_y,
                                    central_picture_ptr->org_x,
                                    ss_x,
                                    ss_y);
        }
#endif
        if (is_highbd) {
            svt_aom_unpack_highbd_pic(centre_pcs->altref_buffer_highbd, central_picture_ptr, ss_x, ss_y);
            EB_FREE_ARRAY(centre_pcs->altref_buffer_highbd[PLANE_Y]);
            if (centre_pcs->tf_ctrls.chroma_lvl) {
                EB_FREE_ARRAY(centre_pcs->altref_buffer_highbd[PLANE_U]);
                EB_FREE_ARRAY(centre_pcs->altref_buffer_highbd[PLANE_V]);
            }
            for (int i = 0; i < (centre_pcs->past_altref_nframes + centre_pcs->future_altref_nframes + 1); i++) {
                if (i != centre_pcs->past_altref_nframes) {
                    EB_FREE_ARRAY(pcs_list[i]->altref_buffer_highbd[PLANE_Y]);
                    if (centre_pcs->tf_ctrls.chroma_lvl) {
                        EB_FREE_ARRAY(pcs_list[i]->altref_buffer_highbd[PLANE_U]);
                        EB_FREE_ARRAY(pcs_list[i]->altref_buffer_highbd[PLANE_V]);
                    }
                }
            }
        }

        // padding + decimation: even if highbd src, this is only performed on the 8 bit buffer (excluding the LSBs)
        pad_and_decimate_filtered_pic(centre_pcs);
        if (centre_pcs->slice_type == I_SLICE) {
            EbPictureBufferDesc* input_pic  = centre_pcs->enhanced_pic;
            centre_pcs->filt_to_unfilt_diff = filt_unfilt_dist(centre_pcs, input_pic, centre_pcs->saved_src_pic);
        }

        // signal that temp filt is done
        svt_post_semaphore(centre_pcs->temp_filt_done_semaphore);
    }

    svt_release_mutex(centre_pcs->temp_filt_mutex);

    return EB_ErrorNone;
}
