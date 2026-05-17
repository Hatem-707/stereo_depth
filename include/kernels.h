#pragma once
#include "rust/cxx.h"
#include <array>


void disparty_map(rust::Slice<const rust::f32> ft_left,
             rust::Slice<const rust::f32> ft_right,
             rust::Slice<const rust::u8> gray_left,
             rust::Slice<const rust::u8> gray_right,
             rust::Slice<rust::f32> res,
             std::array<rust::u32, 2> img_dims);