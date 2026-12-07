from __future__ import annotations

from typing import Tuple

from texturang.nodes import NodeTypeSpec, register_node_type
from texturang.basic_nodes._common import (
    _GRAD3,
    _GRAD4,
    simplex_noise_2d,
    simplex_noise_3d,
    simplex_noise_4d,
    _to_point_array,
    _IMAGE_CACHE,
    load_cached_image,
    _ONNX_SESSION_CACHE,
    load_cached_onnx_session,
    _resize_rgb_array,
    _resize_mask_array,
    _normalize_matte_array,
    _resolve_matting_bg_array,
    _BAYER_4X4,
    _quantize_scalar_array,
    _resolve_input_or_param_rgb,
    _prepare_draw_canvases,
    _tile_offsets,
    _input_points,
    _generate_fallback_checker,
    _math_get_operand,
    _math_broadcast,
    _math_output,
    _math_safe_pow,
    MATH_HEADER_COLOR,
)
from texturang.basic_nodes.fbm_noise import eval_fbm_noise, SPEC as FBM_NOISE_SPEC
from texturang.basic_nodes.worley_noise import eval_worley_noise, SPEC as WORLEY_NOISE_SPEC
from texturang.basic_nodes.open_simplex_noise import eval_open_simplex_noise, SPEC as OPEN_SIMPLEX_NOISE_SPEC
from texturang.basic_nodes.brick_grid import eval_brick_grid, SPEC as BRICK_GRID_SPEC
from texturang.basic_nodes.gradient import eval_gradient, SPEC as GRADIENT_SPEC
from texturang.basic_nodes.grayscale import eval_grayscale, SPEC as GRAYSCALE_SPEC
from texturang.basic_nodes.gaussian_blur import SPEC as GAUSSIAN_BLUR_SPEC
from texturang.basic_nodes.constant_value import eval_constant_value, SPEC as CONSTANT_VALUE_SPEC
from texturang.basic_nodes.constant_point import eval_constant_point, SPEC as CONSTANT_POINT_SPEC
from texturang.basic_nodes.time import eval_time, SPEC as TIME_SPEC
from texturang.basic_nodes.shadertoy import eval_shadertoy, SPEC as SHADERTOY_SPEC
from texturang.basic_nodes.constant_color import eval_constant_color, SPEC as CONSTANT_COLOR_SPEC
from texturang.basic_nodes.palette_color import eval_palette_color, SPEC as PALETTE_COLOR_SPEC
from texturang.basic_nodes.read_image import eval_read_image, SPEC as READ_IMAGE_SPEC
from texturang.basic_nodes.draw_circle import eval_draw_circle, SPEC as DRAW_CIRCLE_SPEC
from texturang.basic_nodes.draw_ellipse import eval_draw_ellipse, SPEC as DRAW_ELLIPSE_SPEC
from texturang.basic_nodes.draw_rectangle import eval_draw_rectangle, SPEC as DRAW_RECTANGLE_SPEC
from texturang.basic_nodes.draw_line import eval_draw_line, SPEC as DRAW_LINE_SPEC
from texturang.basic_nodes.draw_arc_pie import eval_draw_arc_pie, SPEC as DRAW_ARC_PIE_SPEC
from texturang.basic_nodes.draw_polygon import eval_draw_polygon, SPEC as DRAW_POLYGON_SPEC
from texturang.basic_nodes.draw_triangle import eval_draw_triangle, SPEC as DRAW_TRIANGLE_SPEC
from texturang.basic_nodes.draw_text import eval_draw_text, SPEC as DRAW_TEXT_SPEC
from texturang.basic_nodes.canvas import eval_canvas, SPEC as CANVAS_SPEC
from texturang.basic_nodes.domain_warp import eval_domain_warp, SPEC as DOMAIN_WARP_SPEC
from texturang.basic_nodes.levels import eval_levels, SPEC as LEVELS_SPEC
from texturang.basic_nodes.invert import eval_invert, SPEC as INVERT_SPEC
from texturang.basic_nodes.transform_flip import eval_transform_flip, SPEC as TRANSFORM_FLIP_SPEC
from texturang.basic_nodes.transform_rotate import eval_transform_rotate, SPEC as TRANSFORM_ROTATE_SPEC
from texturang.basic_nodes.transform_scale import eval_transform_scale, SPEC as TRANSFORM_SCALE_SPEC
from texturang.basic_nodes.texture_bombing import eval_texture_bombing, SPEC as TEXTURE_BOMBING_SPEC
from texturang.basic_nodes.object_matting import eval_object_matting, SPEC as OBJECT_MATTING_SPEC
from texturang.basic_nodes.filter import eval_filter, SPEC as FILTER_SPEC
from texturang.basic_nodes.bevel_relief import eval_bevel_relief, SPEC as BEVEL_RELIEF_SPEC
from texturang.basic_nodes.concat_points import eval_concat_points, SPEC as CONCAT_POINTS_SPEC
from texturang.basic_nodes.color_ramp import eval_color_ramp, SPEC as COLOR_RAMP_SPEC
from texturang.basic_nodes.blend import eval_blend, SPEC as BLEND_SPEC
from texturang.basic_nodes.hatching_cracks import eval_hatching_cracks, SPEC as HATCHING_CRACKS_SPEC
from texturang.basic_nodes.simplex_plateau import eval_simplex_plateau, SPEC as SIMPLEX_PLATEAU_SPEC
from texturang.basic_nodes.kuwahara import eval_kuwahara, SPEC as KUWAHARA_SPEC
from texturang.basic_nodes.quantize import eval_quantize, SPEC as QUANTIZE_SPEC
from texturang.basic_nodes.sobel_outline import eval_sobel_outline, SPEC as SOBEL_OUTLINE_SPEC
from texturang.basic_nodes.xdog_lines import eval_xdog_lines, SPEC as XDOG_LINES_SPEC
from texturang.basic_nodes.cross_hatch import eval_cross_hatch, SPEC as CROSS_HATCH_SPEC
from texturang.basic_nodes.paper_grain import eval_paper_grain, SPEC as PAPER_GRAIN_SPEC
from texturang.basic_nodes.sample_color import eval_sample_color, SPEC as SAMPLE_COLOR_SPEC
from texturang.basic_nodes.color_mask import eval_color_mask, SPEC as COLOR_MASK_SPEC
from texturang.basic_nodes.subgraph_input import eval_subgraph_input, SPEC as SUBGRAPH_INPUT_SPEC
from texturang.basic_nodes.subgraph_output import eval_subgraph_output, SPEC as SUBGRAPH_OUTPUT_SPEC
from texturang.basic_nodes.call_subgraph import eval_call_subgraph, SPEC as CALL_SUBGRAPH_SPEC
from texturang.basic_nodes.difference import SPEC as DIFFERENCE_SPEC
from texturang.basic_nodes.luminance import SPEC as LUMINANCE_SPEC
from texturang.basic_nodes.find_edges import SPEC as FIND_EDGES_SPEC
from texturang.basic_nodes.output import eval_output, SPEC as OUTPUT_SPEC
from texturang.basic_nodes.tileset_output import eval_tileset_output, SPEC as TILESET_OUTPUT_SPEC
from texturang.basic_nodes.vignette import eval_vignette, SPEC as VIGNETTE_SPEC
from texturang.basic_nodes.math_cos import eval_math_cos, SPEC as MATH_COS_SPEC
from texturang.basic_nodes.math_sin import eval_math_sin, SPEC as MATH_SIN_SPEC
from texturang.basic_nodes.math_tan import eval_math_tan, SPEC as MATH_TAN_SPEC
from texturang.basic_nodes.math_add import eval_math_add, SPEC as MATH_ADD_SPEC
from texturang.basic_nodes.math_sub import eval_math_sub, SPEC as MATH_SUB_SPEC
from texturang.basic_nodes.math_mul import eval_math_mul, SPEC as MATH_MUL_SPEC
from texturang.basic_nodes.math_div import eval_math_div, SPEC as MATH_DIV_SPEC
from texturang.basic_nodes.math_pow import eval_math_pow, SPEC as MATH_POW_SPEC
from texturang.basic_nodes.math_sqrt import eval_math_sqrt, SPEC as MATH_SQRT_SPEC
from texturang.basic_nodes.math_abs import eval_math_abs, SPEC as MATH_ABS_SPEC
from texturang.basic_nodes.math_min import eval_math_min, SPEC as MATH_MIN_SPEC
from texturang.basic_nodes.math_max import eval_math_max, SPEC as MATH_MAX_SPEC
from texturang.basic_nodes.math_clamp import eval_math_clamp, SPEC as MATH_CLAMP_SPEC
from texturang.basic_nodes.math_floor import eval_math_floor, SPEC as MATH_FLOOR_SPEC
from texturang.basic_nodes.math_ceil import eval_math_ceil, SPEC as MATH_CEIL_SPEC
from texturang.basic_nodes.math_round import eval_math_round, SPEC as MATH_ROUND_SPEC
from texturang.basic_nodes.math_sign import eval_math_sign, SPEC as MATH_SIGN_SPEC
from texturang.basic_nodes.math_exp import eval_math_exp, SPEC as MATH_EXP_SPEC
from texturang.basic_nodes.math_log import eval_math_log, SPEC as MATH_LOG_SPEC
from texturang.basic_nodes.math_mod import eval_math_mod, SPEC as MATH_MOD_SPEC
from texturang.basic_nodes.math_atan2 import eval_math_atan2, SPEC as MATH_ATAN2_SPEC
from texturang.basic_nodes.math_negate import eval_math_negate, SPEC as MATH_NEGATE_SPEC
from texturang.basic_nodes.math_fract import eval_math_fract, SPEC as MATH_FRACT_SPEC
from texturang.basic_nodes.math_step import eval_math_step, SPEC as MATH_STEP_SPEC
from texturang.basic_nodes.math_smoothstep import eval_math_smoothstep, SPEC as MATH_SMOOTHSTEP_SPEC
from texturang.basic_nodes.math_lerp import eval_math_lerp, SPEC as MATH_LERP_SPEC
from texturang.basic_nodes.math_node import eval_math_generic, SPEC as MATH_NODE_SPEC

MATH_NODE_SPECS: Tuple[NodeTypeSpec, ...] = (
    MATH_COS_SPEC,
    MATH_SIN_SPEC,
    MATH_TAN_SPEC,
    MATH_ADD_SPEC,
    MATH_SUB_SPEC,
    MATH_MUL_SPEC,
    MATH_DIV_SPEC,
    MATH_POW_SPEC,
    MATH_SQRT_SPEC,
    MATH_ABS_SPEC,
    MATH_MIN_SPEC,
    MATH_MAX_SPEC,
    MATH_CLAMP_SPEC,
    MATH_FLOOR_SPEC,
    MATH_CEIL_SPEC,
    MATH_ROUND_SPEC,
    MATH_SIGN_SPEC,
    MATH_EXP_SPEC,
    MATH_LOG_SPEC,
    MATH_MOD_SPEC,
    MATH_ATAN2_SPEC,
    MATH_NEGATE_SPEC,
    MATH_FRACT_SPEC,
    MATH_STEP_SPEC,
    MATH_SMOOTHSTEP_SPEC,
    MATH_LERP_SPEC,
    MATH_NODE_SPEC,
)

BASIC_NODE_SPECS: Tuple[NodeTypeSpec, ...] = (
    FBM_NOISE_SPEC,
    WORLEY_NOISE_SPEC,
    OPEN_SIMPLEX_NOISE_SPEC,
    BRICK_GRID_SPEC,
    GRADIENT_SPEC,
    GRAYSCALE_SPEC,
    GAUSSIAN_BLUR_SPEC,
    DIFFERENCE_SPEC,
    LUMINANCE_SPEC,
    FIND_EDGES_SPEC,
    CONSTANT_VALUE_SPEC,
    CONSTANT_POINT_SPEC,
    TIME_SPEC,
    SHADERTOY_SPEC,
    CONSTANT_COLOR_SPEC,
    PALETTE_COLOR_SPEC,
    READ_IMAGE_SPEC,
    DRAW_CIRCLE_SPEC,
    DRAW_ELLIPSE_SPEC,
    DRAW_RECTANGLE_SPEC,
    DRAW_LINE_SPEC,
    DRAW_ARC_PIE_SPEC,
    DRAW_POLYGON_SPEC,
    DRAW_TRIANGLE_SPEC,
    DRAW_TEXT_SPEC,
    CANVAS_SPEC,
    DOMAIN_WARP_SPEC,
    LEVELS_SPEC,
    INVERT_SPEC,
    TRANSFORM_FLIP_SPEC,
    TRANSFORM_ROTATE_SPEC,
    TRANSFORM_SCALE_SPEC,
    TEXTURE_BOMBING_SPEC,
    OBJECT_MATTING_SPEC,
    FILTER_SPEC,
    BEVEL_RELIEF_SPEC,
    CONCAT_POINTS_SPEC,
    COLOR_RAMP_SPEC,
    BLEND_SPEC,
    HATCHING_CRACKS_SPEC,
    SIMPLEX_PLATEAU_SPEC,
    KUWAHARA_SPEC,
    QUANTIZE_SPEC,
    SOBEL_OUTLINE_SPEC,
    XDOG_LINES_SPEC,
    CROSS_HATCH_SPEC,
    PAPER_GRAIN_SPEC,
    SAMPLE_COLOR_SPEC,
    COLOR_MASK_SPEC,
    SUBGRAPH_INPUT_SPEC,
    SUBGRAPH_OUTPUT_SPEC,
    CALL_SUBGRAPH_SPEC,
    OUTPUT_SPEC,
    TILESET_OUTPUT_SPEC,
    VIGNETTE_SPEC,
) + MATH_NODE_SPECS


def register_basic_nodes() -> None:
    """Dynamically registers all basic (demo edition) node types."""
    for spec in BASIC_NODE_SPECS:
        register_node_type(spec)


register_basic_nodes()
