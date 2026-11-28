#pragma once

#include <math_constants.h>

#include <svo/Math.hpp>

namespace svo::detail {

constexpr float kGridDdaParallelEpsilon = 1.0e-6f;

struct AabbDevice {
  glm::vec3 min;
  glm::vec3 max;
};

struct GridDdaAxisDevice {
  int cell;
  int step;
  float next_t;
};

struct GridDdaStateDevice {
  AabbDevice bounds;
  glm::vec3 cell_size;
  glm::vec3 origin;
  glm::vec3 walk_direction;
  int resolution;
  float current_t;
  float end_t;
  bool reverse;
  GridDdaAxisDevice x;
  GridDdaAxisDevice y;
  GridDdaAxisDevice z;
};

__device__ inline float next_grid_crossing_device(
    float origin,
    float direction,
    float min_bound,
    float cell_size,
    int resolution,
    int cell,
    int step) noexcept {
  const int plane = cell + (step > 0 ? 1 : 0);
  // The parent span supplies the exit time at the outer grid face.
  if (step == 0 || plane <= 0 || plane >= resolution) {
    return CUDART_INF_F;
  }
  return (min_bound + cell_size * static_cast<float>(plane) - origin) / direction;
}

__device__ inline GridDdaAxisDevice make_grid_dda_axis_device(
    float origin,
    float direction,
    float min_bound,
    float cell_size,
    int resolution,
    float start_t) noexcept {
  const int step = fabsf(direction) <= kGridDdaParallelEpsilon ? 0 : (direction > 0.0f ? 1 : -1);
  const float position = step == 0 ? origin : fmaf(direction, start_t, origin);
  const float local = (position - min_bound) / cell_size;
  const float rounded = roundf(local);
  int cell = max(0, min(resolution - 1, static_cast<int>(floorf(local))));
  if (rounded > 0.0f && rounded < resolution && fabsf(local - rounded) <= 8.0f * kGridDdaParallelEpsilon) {
    const float boundary = fmaf(cell_size, rounded, min_bound);
    // A reconstructed Wide4 plane can round one float above the stationary
    // ray. Keep upper-cell ownership there and use the exact plane for macro grids.
    const float stationary_boundary = resolution == 4 ? nextafterf(boundary, -CUDART_INF_F) : boundary;
    const bool high = step == 0
        ? origin >= stationary_boundary
        : ((boundary - origin) / direction <= start_t) == (step > 0);
    cell = static_cast<int>(rounded) - (high ? 0 : 1);
  }
  return {cell, step, next_grid_crossing_device(origin, direction, min_bound, cell_size, resolution, cell, step)};
}

__device__ inline GridDdaStateDevice make_grid_dda_state_device(
    const AabbDevice& bounds,
    const glm::vec3& origin,
    const glm::vec3& direction,
    float t_near,
    float t_far,
    int resolution,
    bool reverse) noexcept {
  const float clipped_near = fmaxf(t_near, 0.0f);
  const float start_t = reverse ? -t_far : clipped_near;
  const float end_t = reverse ? -clipped_near : t_far;
  const glm::vec3 cell_size = (bounds.max - bounds.min) / static_cast<float>(resolution);
  const glm::vec3 walk = reverse ? -direction : direction;
  return {bounds,
          cell_size,
          origin,
          walk,
          resolution,
          start_t,
          end_t,
          reverse,
          make_grid_dda_axis_device(origin.x, walk.x, bounds.min.x, cell_size.x, resolution, start_t),
          make_grid_dda_axis_device(origin.y, walk.y, bounds.min.y, cell_size.y, resolution, start_t),
          make_grid_dda_axis_device(origin.z, walk.z, bounds.min.z, cell_size.z, resolution, start_t)};
}

__device__ inline void advance_grid_dda_axis_device(
    GridDdaAxisDevice& axis,
    float origin,
    float direction,
    float min_bound,
    float cell_size,
    int resolution) noexcept {
  axis.cell += axis.step;
  axis.next_t = next_grid_crossing_device(origin, direction, min_bound, cell_size, resolution, axis.cell, axis.step);
}

__device__ inline bool next_grid_dda_cell_device(
    GridDdaStateDevice& state,
    glm::ivec3& coordinates,
    float& t_near,
    float& t_far) noexcept {
  if (state.current_t >= state.end_t) {
    return false;
  }

  const float crossing = fminf(state.x.next_t, fminf(state.y.next_t, state.z.next_t));
  const float next_t = fmaxf(state.current_t, fminf(crossing, state.end_t));
  coordinates = {state.x.cell, state.y.cell, state.z.cell};
  t_near = state.reverse ? -next_t : state.current_t;
  t_far = state.reverse ? -state.current_t : next_t;
  state.current_t = next_t;

  // Visit crossings in time order, including distinct crossings less than epsilon apart.
  if (crossing < state.end_t) {
    if (state.x.next_t == crossing) {
      advance_grid_dda_axis_device(
          state.x, state.origin.x, state.walk_direction.x, state.bounds.min.x, state.cell_size.x, state.resolution);
    } else if (state.y.next_t == crossing) {
      advance_grid_dda_axis_device(
          state.y, state.origin.y, state.walk_direction.y, state.bounds.min.y, state.cell_size.y, state.resolution);
    } else {
      advance_grid_dda_axis_device(
          state.z, state.origin.z, state.walk_direction.z, state.bounds.min.z, state.cell_size.z, state.resolution);
    }
  }
  return true;
}

}  // namespace svo::detail
