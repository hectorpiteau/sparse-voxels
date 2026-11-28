#include <svo/CoarseOccupancy.hpp>
#include <svo/DeviceBuffer.hpp>
#include <svo/Octree.hpp>
#include <svo/Renderer.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}

void require_close(float actual, float expected, float tolerance, const std::string& message) {
  if (!(std::fabs(actual - expected) <= tolerance)) {
    std::cerr << message << ": actual=" << actual << " expected=" << expected << '\n';
    std::exit(1);
  }
}

void require_vec_close(const glm::vec3& actual, const glm::vec3& expected, float tolerance, const std::string& message) {
  require_close(actual.x, expected.x, tolerance, message + " x");
  require_close(actual.y, expected.y, tolerance, message + " y");
  require_close(actual.z, expected.z, tolerance, message + " z");
}

void compare_cuda_to_cpu(
    const svo::Octree& octree,
    const std::vector<glm::vec3>& origins,
    const std::vector<glm::vec3>& directions,
    const std::vector<float>& sigma,
    const std::vector<float>& color,
    const svo::RenderOptions& options = {}) {
  const svo::RenderBatch cpu = svo::render_volume_cpu(
      octree, origins, directions, sigma.data(), color.data(), sigma.size(), options);

  auto device_nodes = svo::DeviceBuffer<svo::NodeDescriptor>::from_host(octree.nodes(), svo::Device::CUDA);
  auto device_payload_indices =
      svo::DeviceBuffer<std::uint32_t>::from_host(octree.leaf_payload_indices(), svo::Device::CUDA);
  auto device_origins = svo::DeviceBuffer<glm::vec3>::from_host(origins, svo::Device::CUDA);
  auto device_directions = svo::DeviceBuffer<glm::vec3>::from_host(directions, svo::Device::CUDA);
  auto device_sigma = svo::DeviceBuffer<float>::from_host(sigma, svo::Device::CUDA);
  auto device_color = svo::DeviceBuffer<float>::from_host(color, svo::Device::CUDA);
  svo::DeviceBuffer<glm::vec3> device_rgb(origins.size(), svo::Device::CUDA);
  svo::DeviceBuffer<float> device_depth(origins.size(), svo::Device::CUDA);
  svo::DeviceBuffer<float> device_opacity(origins.size(), svo::Device::CUDA);

  svo::render_volume_cuda(
      device_nodes.data(),
      device_nodes.size(),
      device_payload_indices.data(),
      device_payload_indices.size(),
      octree.max_depth(),
      octree.root_bounds(),
      device_origins.data(),
      device_directions.data(),
      device_sigma.data(),
      device_color.data(),
      device_rgb.data(),
      device_depth.data(),
      device_opacity.data(),
      origins.size(),
      sigma.size(),
      options);

  const std::vector<glm::vec3> cuda_rgb = device_rgb.to_host();
  const std::vector<float> cuda_depth = device_depth.to_host();
  const std::vector<float> cuda_opacity = device_opacity.to_host();
  require(cuda_rgb.size() == cpu.rgb.size(), "CUDA rgb size");
  for (std::size_t index = 0; index < origins.size(); ++index) {
    require_vec_close(cuda_rgb[index], cpu.rgb[index], 2.0e-5f, "CUDA rgb should match CPU");
    if (std::isinf(cpu.depth[index])) {
      require(std::isinf(cuda_depth[index]), "CUDA depth should be inf");
    } else {
      require_close(cuda_depth[index], cpu.depth[index], 2.0e-5f, "CUDA depth should match CPU");
    }
    require_close(cuda_opacity[index], cpu.opacity[index], 2.0e-5f, "CUDA opacity should match CPU");
  }
}

void compare_wide_cuda_to_cpu(
    const svo::Octree& octree,
    const std::vector<glm::vec3>& origins,
    const std::vector<glm::vec3>& directions,
    const std::vector<float>& sigma,
    const std::vector<float>& color,
    const svo::RenderOptions& options = {}) {
  const svo::RenderBatch cpu = svo::render_volume_cpu(
      octree, origins, directions, sigma.data(), color.data(), sigma.size(), options);

  auto device_nodes = svo::DeviceBuffer<svo::WideNodeDescriptor>::from_host(octree.wide_nodes(), svo::Device::CUDA);
  auto device_payload_indices =
      svo::DeviceBuffer<std::uint32_t>::from_host(octree.leaf_payload_indices(), svo::Device::CUDA);
  auto device_origins = svo::DeviceBuffer<glm::vec3>::from_host(origins, svo::Device::CUDA);
  auto device_directions = svo::DeviceBuffer<glm::vec3>::from_host(directions, svo::Device::CUDA);
  auto device_sigma = svo::DeviceBuffer<float>::from_host(sigma, svo::Device::CUDA);
  auto device_color = svo::DeviceBuffer<float>::from_host(color, svo::Device::CUDA);
  svo::DeviceBuffer<glm::vec3> device_rgb(origins.size(), svo::Device::CUDA);
  svo::DeviceBuffer<float> device_depth(origins.size(), svo::Device::CUDA);
  svo::DeviceBuffer<float> device_opacity(origins.size(), svo::Device::CUDA);

  svo::render_volume_wide_cuda(
      device_nodes.data(),
      device_nodes.size(),
      device_payload_indices.data(),
      device_payload_indices.size(),
      octree.max_depth(),
      octree.root_bounds(),
      device_origins.data(),
      device_directions.data(),
      device_sigma.data(),
      device_color.data(),
      device_rgb.data(),
      device_depth.data(),
      device_opacity.data(),
      origins.size(),
      sigma.size(),
      options);

  const std::vector<glm::vec3> cuda_rgb = device_rgb.to_host();
  const std::vector<float> cuda_depth = device_depth.to_host();
  const std::vector<float> cuda_opacity = device_opacity.to_host();
  require(cuda_rgb.size() == cpu.rgb.size(), "wide CUDA rgb size");
  for (std::size_t index = 0; index < origins.size(); ++index) {
    require_vec_close(cuda_rgb[index], cpu.rgb[index], 2.0e-5f, "wide CUDA rgb should match CPU");
    if (std::isinf(cpu.depth[index])) {
      require(std::isinf(cuda_depth[index]), "wide CUDA depth should be inf");
    } else {
      require_close(cuda_depth[index], cpu.depth[index], 2.0e-5f, "wide CUDA depth should match CPU");
    }
    require_close(cuda_opacity[index], cpu.opacity[index], 2.0e-5f, "wide CUDA opacity should match CPU");
  }
}

svo::RenderBatch compare_coarse_cuda_to_direct(
    const svo::Octree& octree,
    const std::vector<glm::vec3>& origins,
    const std::vector<glm::vec3>& directions,
    const std::vector<float>& sigma,
    const std::vector<float>& color,
    int resolution = 16,
    const svo::RenderOptions& options = {},
    svo::TraversalStats* observed = nullptr,
    bool macro_spans = false) {
  auto device_payload_indices =
      svo::DeviceBuffer<std::uint32_t>::from_host(octree.leaf_payload_indices(), svo::Device::CUDA);
  auto device_origins = svo::DeviceBuffer<glm::vec3>::from_host(origins, svo::Device::CUDA);
  auto device_directions = svo::DeviceBuffer<glm::vec3>::from_host(directions, svo::Device::CUDA);
  auto device_sigma = svo::DeviceBuffer<float>::from_host(sigma, svo::Device::CUDA);
  auto device_color = svo::DeviceBuffer<float>::from_host(color, svo::Device::CUDA);
  svo::DeviceBuffer<glm::vec3> direct_rgb(origins.size(), svo::Device::CUDA);
  svo::DeviceBuffer<float> direct_depth(origins.size(), svo::Device::CUDA);
  svo::DeviceBuffer<float> direct_opacity(origins.size(), svo::Device::CUDA);
  svo::DeviceBuffer<glm::vec3> coarse_rgb(origins.size(), svo::Device::CUDA);
  svo::DeviceBuffer<float> coarse_depth(origins.size(), svo::Device::CUDA);
  svo::DeviceBuffer<float> coarse_opacity(origins.size(), svo::Device::CUDA);
  const svo::CoarseOccupancyGrid coarse_grid = svo::CoarseOccupancyGrid::from_octree(octree, resolution);
  svo::DeviceCoarseOccupancyGrid device_coarse(coarse_grid);
  const svo::CoarseOccupancyDeviceView coarse_view = device_coarse.view();
  svo::DeviceBuffer<svo::TraversalStats> stats;
  if (observed != nullptr) {
    stats = svo::DeviceBuffer<svo::TraversalStats>::from_host({{}}, svo::Device::CUDA);
  }
  svo::RenderOptions coarse_options = options;
  coarse_options.stats = stats.data();
  coarse_options.coarse_occupancy = &coarse_view;

  if (octree.branching() == svo::BranchingMode::Wide4) {
    auto device_nodes = svo::DeviceBuffer<svo::WideNodeDescriptor>::from_host(octree.wide_nodes(), svo::Device::CUDA);
    svo::render_volume_wide_cuda(
        device_nodes.data(),
        device_nodes.size(),
        device_payload_indices.data(),
        device_payload_indices.size(),
        octree.max_depth(),
        octree.root_bounds(),
        device_origins.data(),
        device_directions.data(),
        device_sigma.data(),
        device_color.data(),
        direct_rgb.data(),
        direct_depth.data(),
        direct_opacity.data(),
        origins.size(),
        sigma.size(),
        options);
    svo::render_volume_wide_cuda(
        device_nodes.data(),
        device_nodes.size(),
        device_payload_indices.data(),
        device_payload_indices.size(),
        octree.max_depth(),
        octree.root_bounds(),
        device_origins.data(),
        device_directions.data(),
        device_sigma.data(),
        device_color.data(),
        coarse_rgb.data(),
        coarse_depth.data(),
        coarse_opacity.data(),
        origins.size(),
        sigma.size(),
        coarse_options);
  } else {
    auto device_nodes = svo::DeviceBuffer<svo::NodeDescriptor>::from_host(octree.nodes(), svo::Device::CUDA);
    svo::render_volume_cuda(
        device_nodes.data(),
        device_nodes.size(),
        device_payload_indices.data(),
        device_payload_indices.size(),
        octree.max_depth(),
        octree.root_bounds(),
        device_origins.data(),
        device_directions.data(),
        device_sigma.data(),
        device_color.data(),
        direct_rgb.data(),
        direct_depth.data(),
        direct_opacity.data(),
        origins.size(),
        sigma.size(),
        options);
    const auto coarse_render = macro_spans ? svo::render_volume_macro_spans_cuda : svo::render_volume_cuda;
    coarse_render(
        device_nodes.data(),
        device_nodes.size(),
        device_payload_indices.data(),
        device_payload_indices.size(),
        octree.max_depth(),
        octree.root_bounds(),
        device_origins.data(),
        device_directions.data(),
        device_sigma.data(),
        device_color.data(),
        coarse_rgb.data(),
        coarse_depth.data(),
        coarse_opacity.data(),
        origins.size(),
        sigma.size(),
        coarse_options,
        nullptr);
  }

  const std::vector<glm::vec3> direct_rgb_host = direct_rgb.to_host();
  const std::vector<float> direct_depth_host = direct_depth.to_host();
  const std::vector<float> direct_opacity_host = direct_opacity.to_host();
  const std::vector<glm::vec3> coarse_rgb_host = coarse_rgb.to_host();
  const std::vector<float> coarse_depth_host = coarse_depth.to_host();
  const std::vector<float> coarse_opacity_host = coarse_opacity.to_host();
  for (std::size_t index = 0; index < origins.size(); ++index) {
    require_vec_close(coarse_rgb_host[index], direct_rgb_host[index], 3.0e-5f, "coarse render rgb should match direct");
    if (std::isinf(direct_depth_host[index])) {
      require(std::isinf(coarse_depth_host[index]), "coarse render depth should be inf");
    } else {
      require_close(coarse_depth_host[index], direct_depth_host[index], 3.0e-5f, "coarse render depth should match direct");
    }
    require_close(coarse_opacity_host[index], direct_opacity_host[index], 3.0e-5f, "coarse render opacity should match direct");
  }
  if (observed != nullptr) {
    *observed = stats.to_host()[0];
  }
  return {coarse_rgb_host, coarse_depth_host, coarse_opacity_host};
}

svo::RenderBatch compare_intervals_to_direct(
    const svo::Octree& octree,
    const std::vector<glm::vec3>& origins,
    const std::vector<glm::vec3>& directions,
    const std::vector<float>& sigma,
    const std::vector<float>& color,
    const svo::RenderOptions& options = {},
    std::size_t* interval_count = nullptr) {
  auto device_payload_indices =
      svo::DeviceBuffer<std::uint32_t>::from_host(octree.leaf_payload_indices(), svo::Device::CUDA);
  auto device_origins = svo::DeviceBuffer<glm::vec3>::from_host(origins, svo::Device::CUDA);
  auto device_directions = svo::DeviceBuffer<glm::vec3>::from_host(directions, svo::Device::CUDA);
  auto device_sigma = svo::DeviceBuffer<float>::from_host(sigma, svo::Device::CUDA);
  auto device_color = svo::DeviceBuffer<float>::from_host(color, svo::Device::CUDA);
  svo::DeviceBuffer<glm::vec3> direct_rgb(origins.size(), svo::Device::CUDA);
  svo::DeviceBuffer<float> direct_depth(origins.size(), svo::Device::CUDA);
  svo::DeviceBuffer<float> direct_opacity(origins.size(), svo::Device::CUDA);
  svo::DeviceBuffer<glm::vec3> interval_rgb(origins.size(), svo::Device::CUDA);
  svo::DeviceBuffer<float> interval_depth(origins.size(), svo::Device::CUDA);
  svo::DeviceBuffer<float> interval_opacity(origins.size(), svo::Device::CUDA);
  svo::RenderIntervalBuffer intervals;

  if (octree.branching() == svo::BranchingMode::Wide4) {
    auto device_nodes = svo::DeviceBuffer<svo::WideNodeDescriptor>::from_host(octree.wide_nodes(), svo::Device::CUDA);
    svo::render_volume_wide_cuda(
        device_nodes.data(),
        device_nodes.size(),
        device_payload_indices.data(),
        device_payload_indices.size(),
        octree.max_depth(),
        octree.root_bounds(),
        device_origins.data(),
        device_directions.data(),
        device_sigma.data(),
        device_color.data(),
        direct_rgb.data(),
        direct_depth.data(),
        direct_opacity.data(),
        origins.size(),
        sigma.size(),
        options);
    svo::build_render_intervals_wide_cuda(
        device_nodes.data(),
        device_nodes.size(),
        device_payload_indices.data(),
        device_payload_indices.size(),
        octree.max_depth(),
        octree.root_bounds(),
        device_origins.data(),
        device_directions.data(),
        origins.size(),
        options,
        intervals);
  } else {
    auto device_nodes = svo::DeviceBuffer<svo::NodeDescriptor>::from_host(octree.nodes(), svo::Device::CUDA);
    svo::render_volume_cuda(
        device_nodes.data(),
        device_nodes.size(),
        device_payload_indices.data(),
        device_payload_indices.size(),
        octree.max_depth(),
        octree.root_bounds(),
        device_origins.data(),
        device_directions.data(),
        device_sigma.data(),
        device_color.data(),
        direct_rgb.data(),
        direct_depth.data(),
        direct_opacity.data(),
        origins.size(),
        sigma.size(),
        options);
    svo::build_render_intervals_cuda(
        device_nodes.data(),
        device_nodes.size(),
        device_payload_indices.data(),
        device_payload_indices.size(),
        octree.max_depth(),
        octree.root_bounds(),
        device_origins.data(),
        device_directions.data(),
        origins.size(),
        options,
        intervals);
  }

  svo::render_volume_from_intervals_cuda(
      intervals,
      device_sigma.data(),
      device_color.data(),
      interval_rgb.data(),
      interval_depth.data(),
      interval_opacity.data(),
      origins.size(),
      sigma.size(),
      options);

  svo::RenderBatch direct{direct_rgb.to_host(), direct_depth.to_host(), direct_opacity.to_host()};
  const std::vector<glm::vec3> interval_rgb_host = interval_rgb.to_host();
  const std::vector<float> interval_depth_host = interval_depth.to_host();
  const std::vector<float> interval_opacity_host = interval_opacity.to_host();
  for (std::size_t index = 0; index < origins.size(); ++index) {
    require_vec_close(interval_rgb_host[index], direct.rgb[index], 2.0e-5f, "interval rgb should match direct");
    if (std::isinf(direct.depth[index])) {
      require(interval_depth_host[index] == direct.depth[index], "interval depth should be inf");
    } else {
      require_close(interval_depth_host[index], direct.depth[index], 2.0e-5f, "interval depth should match direct");
    }
    require_close(interval_opacity_host[index], direct.opacity[index], 2.0e-5f, "interval opacity should match direct");
  }
  if (interval_count != nullptr) {
    *interval_count = intervals.interval_count;
  }
  return direct;
}

std::pair<std::vector<float>, std::vector<float>> compare_interval_backward_to_direct(
    const svo::Octree& octree,
    const std::vector<glm::vec3>& origins,
    const std::vector<glm::vec3>& directions,
    const std::vector<float>& sigma,
    const std::vector<float>& color,
    const std::vector<glm::vec3>& grad_rgb,
    const std::vector<float>& grad_opacity,
    const svo::RenderOptions& options = {}) {
  auto device_payload_indices =
      svo::DeviceBuffer<std::uint32_t>::from_host(octree.leaf_payload_indices(), svo::Device::CUDA);
  auto device_origins = svo::DeviceBuffer<glm::vec3>::from_host(origins, svo::Device::CUDA);
  auto device_directions = svo::DeviceBuffer<glm::vec3>::from_host(directions, svo::Device::CUDA);
  auto device_sigma = svo::DeviceBuffer<float>::from_host(sigma, svo::Device::CUDA);
  auto device_color = svo::DeviceBuffer<float>::from_host(color, svo::Device::CUDA);
  auto device_grad_rgb = svo::DeviceBuffer<glm::vec3>::from_host(grad_rgb, svo::Device::CUDA);
  auto device_grad_opacity = svo::DeviceBuffer<float>::from_host(grad_opacity, svo::Device::CUDA);
  svo::DeviceBuffer<glm::vec3> interval_rgb(origins.size(), svo::Device::CUDA);
  svo::DeviceBuffer<float> interval_depth(origins.size(), svo::Device::CUDA);
  svo::DeviceBuffer<float> interval_opacity(origins.size(), svo::Device::CUDA);
  svo::DeviceBuffer<float> direct_grad_sigma(sigma.size(), svo::Device::CUDA);
  svo::DeviceBuffer<float> direct_grad_color(color.size(), svo::Device::CUDA);
  svo::DeviceBuffer<float> interval_grad_sigma(sigma.size(), svo::Device::CUDA);
  svo::DeviceBuffer<float> interval_grad_color(color.size(), svo::Device::CUDA);
  const std::vector<float> zero_sigma(sigma.size(), 0.0f);
  const std::vector<float> zero_color(color.size(), 0.0f);
  direct_grad_sigma.copy_from_host(zero_sigma.data(), zero_sigma.size());
  direct_grad_color.copy_from_host(zero_color.data(), zero_color.size());
  interval_grad_sigma.copy_from_host(zero_sigma.data(), zero_sigma.size());
  interval_grad_color.copy_from_host(zero_color.data(), zero_color.size());
  svo::RenderIntervalBuffer intervals;

  if (octree.branching() == svo::BranchingMode::Wide4) {
    auto device_nodes = svo::DeviceBuffer<svo::WideNodeDescriptor>::from_host(octree.wide_nodes(), svo::Device::CUDA);
    svo::render_volume_backward_wide_cuda(
        device_nodes.data(),
        device_nodes.size(),
        device_payload_indices.data(),
        device_payload_indices.size(),
        octree.max_depth(),
        octree.root_bounds(),
        device_origins.data(),
        device_directions.data(),
        device_sigma.data(),
        device_color.data(),
        device_grad_rgb.data(),
        device_grad_opacity.data(),
        direct_grad_sigma.data(),
        direct_grad_color.data(),
        origins.size(),
        sigma.size(),
        options);
    svo::build_render_intervals_wide_cuda(
        device_nodes.data(),
        device_nodes.size(),
        device_payload_indices.data(),
        device_payload_indices.size(),
        octree.max_depth(),
        octree.root_bounds(),
        device_origins.data(),
        device_directions.data(),
        origins.size(),
        options,
        intervals);
  } else {
    auto device_nodes = svo::DeviceBuffer<svo::NodeDescriptor>::from_host(octree.nodes(), svo::Device::CUDA);
    svo::render_volume_backward_cuda(
        device_nodes.data(),
        device_nodes.size(),
        device_payload_indices.data(),
        device_payload_indices.size(),
        octree.max_depth(),
        octree.root_bounds(),
        device_origins.data(),
        device_directions.data(),
        device_sigma.data(),
        device_color.data(),
        device_grad_rgb.data(),
        device_grad_opacity.data(),
        direct_grad_sigma.data(),
        direct_grad_color.data(),
        origins.size(),
        sigma.size(),
        options);
    svo::build_render_intervals_cuda(
        device_nodes.data(),
        device_nodes.size(),
        device_payload_indices.data(),
        device_payload_indices.size(),
        octree.max_depth(),
        octree.root_bounds(),
        device_origins.data(),
        device_directions.data(),
        origins.size(),
        options,
        intervals);
  }

  svo::render_volume_from_intervals_cuda(
      intervals,
      device_sigma.data(),
      device_color.data(),
      interval_rgb.data(),
      interval_depth.data(),
      interval_opacity.data(),
      origins.size(),
      sigma.size(),
      options);
  svo::render_volume_backward_from_intervals_cuda(
      intervals,
      device_sigma.data(),
      device_color.data(),
      device_grad_rgb.data(),
      device_grad_opacity.data(),
      interval_grad_sigma.data(),
      interval_grad_color.data(),
      origins.size(),
      sigma.size(),
      options);

  std::vector<float> direct_sigma = direct_grad_sigma.to_host();
  std::vector<float> direct_color = direct_grad_color.to_host();
  const std::vector<float> interval_sigma = interval_grad_sigma.to_host();
  const std::vector<float> interval_color = interval_grad_color.to_host();
  for (std::size_t index = 0; index < sigma.size(); ++index) {
    require_close(interval_sigma[index], direct_sigma[index], 3.0e-5f, "interval backward sigma should match direct");
  }
  for (std::size_t index = 0; index < color.size(); ++index) {
    require_close(interval_color[index], direct_color[index], 3.0e-5f, "interval backward color should match direct");
  }
  return {std::move(direct_sigma), std::move(direct_color)};
}

svo::RenderBatch compare_layouts_and_strategies(
    int max_depth,
    const std::vector<glm::ivec3>& coordinates,
    const std::vector<glm::vec3>& origins,
    const std::vector<glm::vec3>& directions,
    const svo::RenderOptions& options) {
  std::vector<std::uint32_t> payloads;
  std::vector<float> sigma;
  std::vector<float> color;
  for (std::size_t index = 0; index < coordinates.size(); ++index) {
    payloads.push_back(static_cast<std::uint32_t>(index));
    sigma.push_back(0.5f + 0.25f * static_cast<float>(index % 11));
    color.insert(color.end(), {0.8f, 0.1f * static_cast<float>(index % 7), 0.3f});
  }
  const std::vector<glm::vec3> grad_rgb(origins.size(), {0.25f, -0.5f, 0.75f});
  const std::vector<float> grad_opacity(origins.size(), 0.3f);
  svo::BuildOptions build_options;
  build_options.max_depth = max_depth;
  const svo::Octree octree8 = svo::Octree::from_voxels_cpu(coordinates, payloads, build_options);
  build_options.branching = svo::BranchingMode::Wide4;
  const svo::Octree wide4 = svo::Octree::from_voxels_cpu(coordinates, payloads, build_options);

  const auto octree_render = compare_intervals_to_direct(octree8, origins, directions, sigma, color, options);
  const auto wide_render = compare_intervals_to_direct(wide4, origins, directions, sigma, color, options);
  for (std::size_t ray = 0; ray < origins.size(); ++ray) {
    const std::string context = "layout parity on ray " + std::to_string(ray);
    require_vec_close(wide_render.rgb[ray], octree_render.rgb[ray], 2.0e-5f, context + " rgb");
    if (std::isinf(octree_render.depth[ray])) {
      require(wide_render.depth[ray] == octree_render.depth[ray], context + " miss depth");
    } else {
      require_close(wide_render.depth[ray], octree_render.depth[ray], 2.0e-5f, context + " depth");
    }
    require_close(wide_render.opacity[ray], octree_render.opacity[ray], 2.0e-5f, context + " opacity");
  }

  const auto [octree_sigma, octree_color] =
      compare_interval_backward_to_direct(octree8, origins, directions, sigma, color, grad_rgb, grad_opacity, options);
  const auto [wide_sigma, wide_color] =
      compare_interval_backward_to_direct(wide4, origins, directions, sigma, color, grad_rgb, grad_opacity, options);
  for (std::size_t index = 0; index < sigma.size(); ++index) {
    require_close(wide_sigma[index], octree_sigma[index], 3.0e-5f, "layout parity for density gradient");
  }
  for (std::size_t index = 0; index < color.size(); ++index) {
    require_close(wide_color[index], octree_color[index], 3.0e-5f, "layout parity for color gradient");
  }
  return octree_render;
}

void test_layout_and_strategy_parity_near_child_plane() {
  // Each ray lingers on its starting side of the x=0.25 plane before crossing.
  const std::vector<glm::vec3> origins{
      {0.25f - 2.0e-7f, 0.01f, 0.03f}, {0.25f + 2.0e-7f, 0.01f, 0.03f}};
  const std::vector<glm::vec3> directions{{4.0e-6f, 1.0f, 0.0f}, {-4.0e-6f, 1.0f, 0.0f}};
  svo::RenderOptions options;
  options.far_plane = 0.2f;
  options.background_color = {0.02f, 0.03f, 0.04f};
  compare_layouts_and_strategies(4, {{3, 0, 0}, {4, 0, 0}, {4, 1, 0}, {3, 2, 0}}, origins, directions, options);
}

void test_layout_and_strategy_parity_through_voxel_corner() {
  // Sparse-random benchmark ray 26444 at seed 20260712 clips this voxel
  // for about 6.5e-7 world units, so its opacity is small but its depth is finite.
  const std::vector<glm::ivec3> coordinates{{28, 24, 27}};
  const std::vector<glm::vec3> origins{{-0.349999994f, 0.33719039f, 0.31088835f}};
  const std::vector<glm::vec3> directions{{0.986178875f, 0.0480805896f, 0.15855445f}};
  const auto render = compare_layouts_and_strategies(6, coordinates, origins, directions, {});
  require(render.opacity.front() > 0.0f, "corner ray should contribute opacity");
  require_close(render.depth.front(), 0.798537f, 2.0e-6f, "corner ray depth");

  svo::BuildOptions options;
  options.max_depth = 6;
  for (const auto mode : {svo::BranchingMode::Octree8, svo::BranchingMode::Wide4}) {
    options.branching = mode;
    const auto tree = svo::Octree::from_voxels_cpu(coordinates, options);
    for (const int resolution : {16, 32, 64}) {
      compare_coarse_cuda_to_direct(tree, origins, directions, {1.0f}, {1.0f, 0.0f, 0.0f}, resolution);
    }
  }
}

void test_layout_and_strategy_parity_for_oblique_rays() {
  std::vector<glm::ivec3> coordinates;
  for (int z = 2; z < 14; ++z) {
    for (int y = 2; y < 14; ++y) {
      for (int x = 2; x < 14; ++x) {
        if ((x + 2 * y + 3 * z) % 5 < 2) {
          coordinates.emplace_back(x, y, z);
        }
      }
    }
  }
  std::mt19937 rng(20260712u ^ 0x7217a57du);
  std::uniform_real_distribution<float> uv(0.05f, 0.95f);
  std::uniform_real_distribution<float> jitter(-0.12f, 0.12f);
  std::vector<glm::vec3> origins;
  std::vector<glm::vec3> directions;
  for (int ray = 0; ray < 256; ++ray) {
    const float side = ray % 2 == 0 ? 1.0f : -1.0f;
    const float y = uv(rng);
    const float z = uv(rng);
    origins.emplace_back(0.5f - side * 0.85f, y, z);
    directions.emplace_back(side, 0.5f - y + jitter(rng), 0.5f - z + jitter(rng));
  }
  svo::RenderOptions options;
  options.near_plane = 0.45f;
  options.far_plane = 1.12f;
  options.background_color = {0.02f, 0.03f, 0.04f};
  compare_layouts_and_strategies(4, coordinates, origins, directions, options);
}

void test_cuda_matches_cpu_for_dense_tree() {
  svo::BuildOptions build_options;
  build_options.max_depth = 1;
  const svo::Octree octree = svo::Octree::from_voxels_cpu(
      {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}, {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1}},
      build_options);
  const std::vector<glm::vec3> origins{{-1.0f, 0.25f, 0.25f}, {-1.0f, 0.75f, 0.75f}, {0.25f, 0.25f, -1.0f}};
  const std::vector<glm::vec3> directions{{1.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
  const std::vector<float> sigma{0.2f, 0.5f, 0.8f, 1.1f, 1.4f, 1.7f, 2.0f, 2.3f};
  const std::vector<float> color{
      1.0f, 0.0f, 0.0f,
      0.0f, 1.0f, 0.0f,
      0.0f, 0.0f, 1.0f,
      1.0f, 1.0f, 0.0f,
      1.0f, 0.0f, 1.0f,
      0.0f, 1.0f, 1.0f,
      0.5f, 0.5f, 0.5f,
      1.0f, 1.0f, 1.0f};
  svo::RenderOptions options;
  options.background_color = {0.01f, 0.02f, 0.03f};
  compare_cuda_to_cpu(octree, origins, directions, sigma, color, options);
}

void test_wide_cuda_matches_cpu() {
  svo::BuildOptions build_options;
  build_options.max_depth = 4;
  build_options.branching = svo::BranchingMode::Wide4;
  const svo::Octree octree = svo::Octree::from_voxels_cpu(
      {{0, 0, 0}, {4, 4, 4}, {15, 15, 15}},
      build_options);
  const std::vector<glm::vec3> origins{
      {-1.0f, 0.03125f, 0.03125f},
      {-1.0f, 0.28125f, 0.28125f},
      {2.0f, 0.96875f, 0.96875f},
      {-1.0f, 0.5f, 0.5f}};
  const std::vector<glm::vec3> directions{
      {1.0f, 0.0f, 0.0f},
      {1.0f, 0.0f, 0.0f},
      {-1.0f, 0.0f, 0.0f},
      {1.0f, 0.0f, 0.0f}};
  const std::vector<float> sigma{1.0f, 2.0f, 3.0f};
  const std::vector<float> color{
      1.0f, 0.0f, 0.0f,
      0.0f, 1.0f, 0.0f,
      0.0f, 0.0f, 1.0f};
  svo::RenderOptions options;
  options.background_color = {0.01f, 0.02f, 0.03f};
  compare_wide_cuda_to_cpu(octree, origins, directions, sigma, color, options);
}

void test_coarse_accelerated_render_matches_direct() {
  std::vector<glm::ivec3> coordinates;
  for (int z = 4; z < 12; ++z) {
    for (int y = 4; y < 12; ++y) {
      for (int x = 4; x < 12; ++x) {
        const int dx = x - 8;
        const int dy = y - 8;
        const int dz = z - 8;
        if (dx * dx + dy * dy + dz * dz <= 18) {
          coordinates.emplace_back(x, y, z);
        }
      }
    }
  }
  const std::vector<glm::vec3> origins{
      {-1.0f, 0.5f, 0.5f},
      {-1.0f, 0.25f, 0.5f},
      {-1.0f, 0.5f, 0.25f},
      {-1.0f, 0.9f, 0.9f},
      {0.5f, 0.5f, 0.5f},
  };
  const std::vector<glm::vec3> directions{
      {1.0f, 0.0f, 0.0f},
      {1.0f, 0.15f, 0.0f},
      {1.0f, 0.0f, 0.15f},
      {1.0f, 0.0f, 0.0f},
      {1.0f, 0.0f, 0.0f},
  };

  svo::BuildOptions options;
  options.max_depth = 4;
  const svo::Octree octree8 = svo::Octree::from_voxels_cpu(coordinates, options);
  std::vector<float> sigma(octree8.num_leaves(), 1.25f);
  std::vector<float> color(octree8.num_leaves() * 3u, 0.0f);
  for (std::size_t index = 0; index < octree8.num_leaves(); ++index) {
    color[index * 3u + 0u] = static_cast<float>((index % 3u) == 0u);
    color[index * 3u + 1u] = static_cast<float>((index % 3u) == 1u);
    color[index * 3u + 2u] = static_cast<float>((index % 3u) == 2u);
  }
  compare_coarse_cuda_to_direct(octree8, origins, directions, sigma, color);

  options.branching = svo::BranchingMode::Wide4;
  const svo::Octree wide4 = svo::Octree::from_voxels_cpu(coordinates, options);
  sigma.assign(wide4.num_leaves(), 1.25f);
  color.assign(wide4.num_leaves() * 3u, 0.0f);
  for (std::size_t index = 0; index < wide4.num_leaves(); ++index) {
    color[index * 3u + 0u] = static_cast<float>((index % 3u) == 0u);
    color[index * 3u + 1u] = static_cast<float>((index % 3u) == 1u);
    color[index * 3u + 2u] = static_cast<float>((index % 3u) == 2u);
  }
  compare_coarse_cuda_to_direct(wide4, origins, directions, sigma, color);
}

void test_macro_span_compositing() {
  svo::BuildOptions build;
  build.max_depth = 6;
  build.root_bounds = {glm::vec3{2.0f, -3.0f, 4.0f}, glm::vec3{4.0f, -1.0f, 6.0f}};
  const auto single = svo::Octree::from_leaf_specs_cpu({{{0, 0, 0}, 2, 0}}, build);
  const auto two = svo::Octree::from_leaf_specs_cpu(
      {{{0, 0, 0}, 2, 0}, {{48, 0, 0}, 2, 1}, {{24, 2, 6}, 6, 1}}, build);
  const auto tied = svo::Octree::from_leaf_specs_cpu(
      {{{0, 0, 0}, 2, 0}, {{0, 16, 0}, 2, 1}, {{48, 0, 0}, 2, 1}}, build);
  const glm::vec3 origin{1.0f, -2.8f, 4.2f};
  const glm::vec3 forward{3.0f, 0.0f, 0.0f};
  const std::vector<float> colors{0.9f, 0.1f, 0.2f, 0.1f, 0.4f, 0.8f};
  svo::RenderOptions render;
  render.background_color = {0.1f, 0.2f, 0.3f};
  for (const int resolution : {16, 32, 64}) {
    render.near_plane = 1.08f;
    render.far_plane = 1.42f;
    svo::TraversalStats stats;
    const auto clipped = compare_coarse_cuda_to_direct(
        single, {origin}, {forward}, {6.0f, 0.0f}, colors, resolution, render, &stats, true);
    require_close(clipped.depth[0], 1.25f, 2.0e-6f, "a macro-spanning leaf must use its full clipped midpoint");
    require_close(clipped.opacity[0], 1.0f - std::exp(-6.0f * 0.34f), 2.0e-6f, "clipped leaf opacity");
    require(stats.leaf_segments == 1, "a macro-spanning leaf must be composited once");

    render.near_plane = 0.0f;
    render.far_plane = 10.0f;
    const auto hits = compare_coarse_cuda_to_direct(
        two, {origin}, {forward}, {1.0f, 2.0f}, colors, resolution, render, &stats, true);
    require(stats.leaf_segments == 2, "both disconnected spans must contribute");
    const float first = 1.0f - std::exp(-0.5f);
    const float second = std::exp(-0.5f) * (1.0f - std::exp(-1.0f));
    require_close(hits.depth[0], (first * 1.25f + second * 2.75f) / (first + second), 2.0e-6f,
                  "depth must carry transmittance across the gap");
    require(stats.macro_cells_skipped > 0 && stats.macro_tree_entries == 2,
            "the compositor must visit the gap between occupied spans");
    const auto clipped_nodes = stats.nodes_visited;
    compare_coarse_cuda_to_direct(two, {origin}, {forward}, {1.0f, 2.0f}, colors, resolution, render, &stats);
    require(clipped_nodes < stats.nodes_visited, "span clipping must prune the off-ray branch in the gap");

    render.early_stop_transmittance = 0.2f;
    const auto stopped = compare_coarse_cuda_to_direct(
        two, {origin}, {forward}, {12.0f, 9.0f}, colors, resolution, render, &stats, true);
    require(stats.early_terminations == 1 && stats.leaf_segments == 1, "terminate after the full first leaf");
    require_close(stopped.depth[0], 1.25f, 2.0e-6f, "early stop must keep the first leaf midpoint");
    render.early_stop_transmittance = 1.0e-4f;

    const float inf = std::numeric_limits<float>::infinity();
    const auto boundary = compare_coarse_cuda_to_direct(
        tied,
        {{1.0f, -2.5f, 4.2f}, {1.0f, -4.0f, 3.0f}, {5.0f, -2.8f, 4.2f},
         {2.2f, -2.8f, 4.2f}, {1.0f, -1.2f, 4.2f}, {inf, 0.0f, 0.0f}, origin, origin},
        {forward, {1, 1, 1}, {-2, 0, 0}, forward, forward, forward, {0, 0, 0}, {inf, 0, 0}},
        {3.0f, 4.0f}, colors, resolution, render, nullptr, true);
    require_close(boundary.opacity[0], 1.0f - std::exp(-5.5f), 2.0e-6f, "closed stationary slabs must both contribute");
    for (std::size_t i = 0; i < 4; ++i) {
      require(std::isfinite(boundary.depth[i]), "boundary, reverse and inside rays must hit");
    }
    for (std::size_t i = 4; i < boundary.depth.size(); ++i) {
      require(boundary.depth[i] == inf && boundary.opacity[i] == 0.0f, "invalid and missed rays must retain miss values");
      require_vec_close(boundary.rgb[i], render.background_color, 0.0f, "miss background");
    }
  }

  // A translated root whose recursive splits cannot be certified against the
  // flat grid must retain direct results, including on faces.
  build.root_bounds[0].x += 0.1f;
  build.root_bounds[1].x += 0.1f;
  const auto unaligned = svo::Octree::from_leaf_specs_cpu({{{0, 0, 0}, 2, 0}}, build);
  svo::TraversalStats stats;
  const auto fallback = compare_coarse_cuda_to_direct(
      unaligned, {origin}, {forward}, {6.0f, 0.0f}, colors, 32, render, &stats, true);
  require(stats.macro_cells_tested == 0 && stats.leaf_segments == 1, "unaligned bounds should use direct");
  require_close(fallback.depth[0], 1.35f, 2.0e-6f, "unaligned fallback midpoint");

  build.root_bounds = svo::default_root_bounds();
  std::vector<glm::ivec3> alternating;
  for (int x = 0; x < 64; x += 2) {
    alternating.emplace_back(x, 0, 0);
  }
  const auto overflow = svo::Octree::from_voxels_cpu(alternating, std::vector<std::uint32_t>(32, 0u), build);
  compare_coarse_cuda_to_direct(
      overflow, {{-1, 0.008f, 0.008f}}, {forward}, {2.0f, 0.0f}, colors, 64, render, &stats, true);
  require(stats.macro_cells_tested > 0 && stats.macro_tree_entries == 0 && stats.leaf_segments == 32,
          "ray with too many spans should restart through direct");
}

void test_cuda_matches_cpu_for_sparse_tree_and_clipping() {
  svo::BuildOptions build_options;
  build_options.max_depth = 2;
  const svo::Octree octree = svo::Octree::from_voxels_cpu({{0, 0, 0}, {3, 0, 0}, {3, 3, 3}}, build_options);
  const std::vector<glm::vec3> origins{{-1.0f, 0.125f, 0.125f}, {-1.0f, 0.875f, 0.875f}};
  const std::vector<glm::vec3> directions{{1.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}};
  const std::vector<float> sigma{1.0f, 2.0f, 3.0f};
  const std::vector<float> color{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
  svo::RenderOptions options;
  options.near_plane = 0.5f;
  options.far_plane = 2.0f;
  compare_cuda_to_cpu(octree, origins, directions, sigma, color, options);
}

void test_interval_forward_matches_direct_octree8() {
  svo::BuildOptions build_options;
  build_options.max_depth = 2;
  const svo::Octree octree = svo::Octree::from_voxels_cpu({{0, 0, 0}, {1, 1, 1}, {3, 3, 3}}, build_options);
  const std::vector<glm::vec3> origins{{-1.0f, 0.125f, 0.125f}, {-1.0f, 0.375f, 0.375f}, {2.0f, 0.875f, 0.875f}};
  const std::vector<glm::vec3> directions{{1.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {-1.0f, 0.0f, 0.0f}};
  const std::vector<float> sigma{1.0f, 2.0f, 3.0f};
  const std::vector<float> color{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
  svo::RenderOptions options;
  options.background_color = {0.01f, 0.02f, 0.03f};
  compare_intervals_to_direct(octree, origins, directions, sigma, color, options);
}

void test_interval_forward_matches_direct_wide4() {
  svo::BuildOptions build_options;
  build_options.max_depth = 4;
  build_options.branching = svo::BranchingMode::Wide4;
  const svo::Octree octree = svo::Octree::from_voxels_cpu({{0, 0, 0}, {4, 4, 4}, {15, 15, 15}}, build_options);
  const std::vector<glm::vec3> origins{
      {-1.0f, 0.03125f, 0.03125f},
      {-1.0f, 0.28125f, 0.28125f},
      {2.0f, 0.96875f, 0.96875f}};
  const std::vector<glm::vec3> directions{{1.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {-1.0f, 0.0f, 0.0f}};
  const std::vector<float> sigma{1.0f, 2.0f, 3.0f};
  const std::vector<float> color{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
  compare_intervals_to_direct(octree, origins, directions, sigma, color);
}

void test_wide_axis_aligned_ray_on_stationary_plane() {
  svo::BuildOptions options;
  options.max_depth = 6;
  options.branching = svo::BranchingMode::Wide4;
  options.root_bounds = {glm::vec3{-0.367f, -0.277f, 0.134f}, glm::vec3{1.812f, 0.071f, 2.287f}};
  const auto tree = svo::Octree::from_voxels_cpu({{30, 3, 26}}, options);
  const glm::vec3 origin{-0.217193663f, -0.26068753f, 1.02547646f};
  std::size_t interval_count = 0;
  const auto result = compare_intervals_to_direct(
      tree, {origin}, {{1.0f, 0.0f, 0.0f}}, {200.0f}, {1.0f, 0.0f, 0.0f}, {}, &interval_count);
  const float cell_width = (options.root_bounds[1].x - options.root_bounds[0].x) / 64.0f;
  const float opacity = 1.0f - std::exp(-200.0f * cell_width);
  require_close(result.opacity[0], opacity, 2.0e-5f, "stationary-plane CUDA Wide4 opacity");
  require_vec_close(result.rgb[0], {opacity, 0.0f, 0.0f}, 2.0e-5f, "stationary-plane CUDA Wide4 RGB");
  require_close(
      result.depth[0], options.root_bounds[0].x + 30.5f * cell_width - origin.x,
      2.0e-5f, "stationary-plane CUDA Wide4 depth");
  require(interval_count == 1, "stationary-plane CUDA Wide4 ray should emit one interval");
}

void test_wide_axis_aligned_ray_below_stationary_plane() {
  svo::BuildOptions options;
  options.max_depth = 4;
  options.branching = svo::BranchingMode::Wide4;
  const auto tree = svo::Octree::from_voxels_cpu({{3, 0, 0}}, options);
  const std::vector<glm::vec3> origins{{0.25f - 2.0e-7f, -1.0f, 0.03f}, {0.25f, -1.0f, 0.03f}};
  const std::vector<glm::vec3> directions(2, {0.0f, 1.0f, 0.0f});
  std::size_t interval_count = 0;
  const auto result = compare_intervals_to_direct(
      tree, origins, directions, {1.0f}, {1.0f, 0.0f, 0.0f}, {}, &interval_count);
  require_close(
      result.opacity[0], 1.0f - std::exp(-1.0f / 16.0f), 2.0e-5f, "lower-side CUDA Wide4 opacity");
  require_close(result.depth[0], 1.0f + 0.5f / 16.0f, 2.0e-5f, "lower-side CUDA Wide4 depth");
  require(
      result.opacity[1] == 0.0f && std::isinf(result.depth[1]), "CUDA stationary plane should select the upper cell");
  require(interval_count == 1, "only the lower-side CUDA Wide4 ray should emit an interval");
}

void test_interval_forward_handles_more_than_fixed_segment_cache() {
  svo::BuildOptions build_options;
  build_options.max_depth = 10;
  std::vector<glm::ivec3> coords;
  coords.reserve(1024);
  for (int x = 0; x < 1024; ++x) {
    coords.push_back({x, 512, 512});
  }
  const svo::Octree octree = svo::Octree::from_voxels_cpu(coords, build_options);
  const std::vector<glm::vec3> origins{{-1.0f, 512.5f / 1024.0f, 512.5f / 1024.0f}};
  const std::vector<glm::vec3> directions{{1.0f, 0.0f, 0.0f}};
  std::vector<float> sigma(coords.size(), 0.01f);
  std::vector<float> color(coords.size() * 3u, 0.25f);
  compare_intervals_to_direct(octree, origins, directions, sigma, color);
}

void test_interval_backward_matches_direct_octree8() {
  svo::BuildOptions build_options;
  build_options.max_depth = 2;
  const svo::Octree octree = svo::Octree::from_voxels_cpu({{0, 0, 0}, {1, 1, 1}, {3, 3, 3}}, build_options);
  const std::vector<glm::vec3> origins{{-1.0f, 0.125f, 0.125f}, {-1.0f, 0.375f, 0.375f}, {2.0f, 0.875f, 0.875f}};
  const std::vector<glm::vec3> directions{{1.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {-1.0f, 0.0f, 0.0f}};
  const std::vector<float> sigma{1.0f, 2.0f, 3.0f};
  const std::vector<float> color{1.0f, 0.2f, 0.0f, 0.0f, 1.0f, 0.4f, 0.0f, 0.0f, 1.0f};
  const std::vector<glm::vec3> grad_rgb{{0.7f, 0.2f, 0.1f}, {0.3f, 0.8f, 0.5f}, {0.4f, 0.1f, 0.9f}};
  const std::vector<float> grad_opacity{0.4f, 0.5f, 0.6f};
  svo::RenderOptions options;
  options.background_color = {0.01f, 0.02f, 0.03f};
  compare_interval_backward_to_direct(octree, origins, directions, sigma, color, grad_rgb, grad_opacity, options);
}

void test_interval_backward_matches_direct_wide4() {
  svo::BuildOptions build_options;
  build_options.max_depth = 4;
  build_options.branching = svo::BranchingMode::Wide4;
  const svo::Octree octree = svo::Octree::from_voxels_cpu({{0, 0, 0}, {4, 4, 4}, {15, 15, 15}}, build_options);
  const std::vector<glm::vec3> origins{
      {-1.0f, 0.03125f, 0.03125f},
      {-1.0f, 0.28125f, 0.28125f},
      {2.0f, 0.96875f, 0.96875f}};
  const std::vector<glm::vec3> directions{{1.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {-1.0f, 0.0f, 0.0f}};
  const std::vector<float> sigma{1.0f, 2.0f, 3.0f};
  const std::vector<float> color{1.0f, 0.2f, 0.0f, 0.0f, 1.0f, 0.4f, 0.0f, 0.0f, 1.0f};
  const std::vector<glm::vec3> grad_rgb{{0.7f, 0.2f, 0.1f}, {0.3f, 0.8f, 0.5f}, {0.4f, 0.1f, 0.9f}};
  const std::vector<float> grad_opacity{0.4f, 0.5f, 0.6f};
  compare_interval_backward_to_direct(octree, origins, directions, sigma, color, grad_rgb, grad_opacity);
}

void test_interval_backward_matches_direct_with_early_stop_and_negative_sigma() {
  svo::BuildOptions build_options;
  build_options.max_depth = 1;
  const svo::Octree octree = svo::Octree::from_voxels_cpu({{0, 0, 0}, {1, 0, 0}}, build_options);
  const std::vector<glm::vec3> origins{{-1.0f, 0.25f, 0.25f}};
  const std::vector<glm::vec3> directions{{1.0f, 0.0f, 0.0f}};
  const std::vector<float> sigma{10.0f, -1.0f};
  const std::vector<float> color{1.0f, 0.2f, 0.0f, 0.0f, 1.0f, 0.4f};
  const std::vector<glm::vec3> grad_rgb{{0.7f, 0.2f, 0.1f}};
  const std::vector<float> grad_opacity{0.4f};
  svo::RenderOptions options;
  options.early_stop_transmittance = 0.1f;
  compare_interval_backward_to_direct(octree, origins, directions, sigma, color, grad_rgb, grad_opacity, options);
}

void test_interval_backward_matches_direct_empty_and_zero_rays() {
  svo::BuildOptions build_options;
  build_options.max_depth = 1;
  const svo::Octree empty = svo::Octree::from_voxels_cpu({}, build_options);
  compare_interval_backward_to_direct(
      empty,
      {{-1.0f, 0.25f, 0.25f}},
      {{1.0f, 0.0f, 0.0f}},
      {},
      {},
      {{0.7f, 0.2f, 0.1f}},
      {0.4f});

  const svo::Octree single = svo::Octree::from_voxels_cpu({{0, 0, 0}}, build_options);
  compare_interval_backward_to_direct(single, {}, {}, {1.0f}, {1.0f, 0.0f, 0.0f}, {}, {});
}

void test_interval_backward_before_forward_fails_clearly() {
  svo::BuildOptions build_options;
  build_options.max_depth = 0;
  const svo::Octree octree = svo::Octree::from_voxels_cpu({{0, 0, 0}}, build_options);
  const std::vector<glm::vec3> origins{{-1.0f, 0.5f, 0.5f}};
  const std::vector<glm::vec3> directions{{1.0f, 0.0f, 0.0f}};
  const std::vector<float> sigma{1.0f};
  const std::vector<float> color{1.0f, 0.0f, 0.0f};
  const std::vector<glm::vec3> grad_rgb{{1.0f, 1.0f, 1.0f}};
  const std::vector<float> grad_opacity{1.0f};
  const std::vector<float> zero_sigma{0.0f};
  const std::vector<float> zero_color{0.0f, 0.0f, 0.0f};

  auto device_nodes = svo::DeviceBuffer<svo::NodeDescriptor>::from_host(octree.nodes(), svo::Device::CUDA);
  auto device_payload_indices =
      svo::DeviceBuffer<std::uint32_t>::from_host(octree.leaf_payload_indices(), svo::Device::CUDA);
  auto device_origins = svo::DeviceBuffer<glm::vec3>::from_host(origins, svo::Device::CUDA);
  auto device_directions = svo::DeviceBuffer<glm::vec3>::from_host(directions, svo::Device::CUDA);
  auto device_sigma = svo::DeviceBuffer<float>::from_host(sigma, svo::Device::CUDA);
  auto device_color = svo::DeviceBuffer<float>::from_host(color, svo::Device::CUDA);
  auto device_grad_rgb = svo::DeviceBuffer<glm::vec3>::from_host(grad_rgb, svo::Device::CUDA);
  auto device_grad_opacity = svo::DeviceBuffer<float>::from_host(grad_opacity, svo::Device::CUDA);
  auto device_grad_sigma = svo::DeviceBuffer<float>::from_host(zero_sigma, svo::Device::CUDA);
  auto device_grad_color = svo::DeviceBuffer<float>::from_host(zero_color, svo::Device::CUDA);
  svo::RenderIntervalBuffer intervals;
  svo::build_render_intervals_cuda(
      device_nodes.data(),
      device_nodes.size(),
      device_payload_indices.data(),
      device_payload_indices.size(),
      octree.max_depth(),
      octree.root_bounds(),
      device_origins.data(),
      device_directions.data(),
      origins.size(),
      {},
      intervals);

  bool failed = false;
  try {
    svo::render_volume_backward_from_intervals_cuda(
        intervals,
        device_sigma.data(),
        device_color.data(),
        device_grad_rgb.data(),
        device_grad_opacity.data(),
        device_grad_sigma.data(),
        device_grad_color.data(),
        origins.size(),
        sigma.size());
  } catch (const svo::ValidationError& error) {
    failed = std::string(error.what()).find("run interval forward before backward") != std::string::npos;
  }
  require(failed, "interval backward before forward should fail clearly");
}


void test_ray_color_consistency_uses_opacity_weights() {
  svo::BuildOptions build_options;
  build_options.max_depth = 1;
  const svo::Octree octree = svo::Octree::from_voxels_cpu({{0, 0, 0}, {1, 0, 0}}, build_options);
  const std::vector<glm::vec3> origins{{-1.0f, 0.25f, 0.25f}};
  const std::vector<glm::vec3> directions{{1.0f, 0.0f, 0.0f}};
  const std::vector<float> sigma{0.25f, 2.0f};
  const std::vector<float> color{0.2f, 0.0f, 0.0f, 0.8f, 0.0f, 0.0f};
  const std::vector<glm::vec3> target_rgb{{0.0f, 0.0f, 0.0f}};

  auto device_nodes = svo::DeviceBuffer<svo::NodeDescriptor>::from_host(octree.nodes(), svo::Device::CUDA);
  auto device_payload_indices =
      svo::DeviceBuffer<std::uint32_t>::from_host(octree.leaf_payload_indices(), svo::Device::CUDA);
  auto device_origins = svo::DeviceBuffer<glm::vec3>::from_host(origins, svo::Device::CUDA);
  auto device_directions = svo::DeviceBuffer<glm::vec3>::from_host(directions, svo::Device::CUDA);
  auto device_sigma = svo::DeviceBuffer<float>::from_host(sigma, svo::Device::CUDA);
  auto device_color = svo::DeviceBuffer<float>::from_host(color, svo::Device::CUDA);
  auto device_target_rgb = svo::DeviceBuffer<glm::vec3>::from_host(target_rgb, svo::Device::CUDA);
  auto device_grad_loss = svo::DeviceBuffer<float>::from_host({1.0f}, svo::Device::CUDA);
  auto device_grad_color =
      svo::DeviceBuffer<float>::from_host(std::vector<float>(color.size(), 0.0f), svo::Device::CUDA);
  svo::DeviceBuffer<glm::vec3> device_rgb(origins.size(), svo::Device::CUDA);
  svo::DeviceBuffer<float> device_depth(origins.size(), svo::Device::CUDA);
  svo::DeviceBuffer<float> device_opacity(origins.size(), svo::Device::CUDA);
  svo::DeviceBuffer<float> device_loss(1, svo::Device::CUDA);
  svo::DeviceBuffer<float> device_total_weight(1, svo::Device::CUDA);
  svo::RenderIntervalBuffer intervals;

  svo::build_render_intervals_cuda(
      device_nodes.data(),
      device_nodes.size(),
      device_payload_indices.data(),
      device_payload_indices.size(),
      octree.max_depth(),
      octree.root_bounds(),
      device_origins.data(),
      device_directions.data(),
      origins.size(),
      {},
      intervals);
  svo::render_volume_from_intervals_cuda(
      intervals,
      device_sigma.data(),
      device_color.data(),
      device_rgb.data(),
      device_depth.data(),
      device_opacity.data(),
      origins.size(),
      sigma.size());
  svo::ray_color_consistency_loss_forward_cuda(
      intervals,
      device_color.data(),
      device_target_rgb.data(),
      device_loss.data(),
      device_total_weight.data(),
      origins.size(),
      sigma.size(),
      false,
      0.1f);
  svo::ray_color_consistency_loss_backward_cuda(
      intervals,
      device_color.data(),
      device_target_rgb.data(),
      device_grad_loss.data(),
      device_total_weight.data(),
      device_grad_color.data(),
      origins.size(),
      sigma.size(),
      false,
      0.1f);

  const float alpha0 = 1.0f - std::exp(-sigma[0] * 0.5f);
  const float alpha1 = 1.0f - std::exp(-sigma[1] * 0.5f);
  const float weight0 = alpha0;
  const float weight1 = (1.0f - alpha0) * alpha1;
  const float total_weight = weight0 + weight1;
  const float expected_loss = (weight0 * color[0] * color[0] + weight1 * color[3] * color[3]) / total_weight;
  const std::vector<float> actual_loss = device_loss.to_host();
  const std::vector<float> actual_grad_color = device_grad_color.to_host();
  require_close(actual_loss[0], expected_loss, 2.0e-5f, "ray color opacity-weighted loss");
  require_close(actual_grad_color[0], 2.0f * weight0 * color[0] / total_weight, 2.0e-5f, "ray color first gradient");
  require_close(actual_grad_color[3], 2.0f * weight1 * color[3] / total_weight, 2.0e-5f, "ray color second gradient");
}


void test_cuda_backward_single_leaf_matches_analytic_gradient() {
  svo::BuildOptions build_options;
  build_options.max_depth = 0;
  const svo::Octree octree = svo::Octree::from_voxels_cpu({{0, 0, 0}}, build_options);
  const std::vector<glm::vec3> origins{{-1.0f, 0.5f, 0.5f}};
  const std::vector<glm::vec3> directions{{1.0f, 0.0f, 0.0f}};
  const std::vector<float> sigma{2.0f};
  const std::vector<float> color{0.8f, 0.2f, 0.1f};
  const std::vector<glm::vec3> grad_rgb{{1.0f, 1.0f, 1.0f}};
  const std::vector<float> grad_opacity{1.0f};
  const std::vector<float> zeros_sigma{0.0f};
  const std::vector<float> zeros_color{0.0f, 0.0f, 0.0f};

  auto device_nodes = svo::DeviceBuffer<svo::NodeDescriptor>::from_host(octree.nodes(), svo::Device::CUDA);
  auto device_payload_indices =
      svo::DeviceBuffer<std::uint32_t>::from_host(octree.leaf_payload_indices(), svo::Device::CUDA);
  auto device_origins = svo::DeviceBuffer<glm::vec3>::from_host(origins, svo::Device::CUDA);
  auto device_directions = svo::DeviceBuffer<glm::vec3>::from_host(directions, svo::Device::CUDA);
  auto device_sigma = svo::DeviceBuffer<float>::from_host(sigma, svo::Device::CUDA);
  auto device_color = svo::DeviceBuffer<float>::from_host(color, svo::Device::CUDA);
  auto device_grad_rgb = svo::DeviceBuffer<glm::vec3>::from_host(grad_rgb, svo::Device::CUDA);
  auto device_grad_opacity = svo::DeviceBuffer<float>::from_host(grad_opacity, svo::Device::CUDA);
  auto device_grad_sigma = svo::DeviceBuffer<float>::from_host(zeros_sigma, svo::Device::CUDA);
  auto device_grad_color = svo::DeviceBuffer<float>::from_host(zeros_color, svo::Device::CUDA);

  svo::render_volume_backward_cuda(
      device_nodes.data(),
      device_nodes.size(),
      device_payload_indices.data(),
      device_payload_indices.size(),
      octree.max_depth(),
      octree.root_bounds(),
      device_origins.data(),
      device_directions.data(),
      device_sigma.data(),
      device_color.data(),
      device_grad_rgb.data(),
      device_grad_opacity.data(),
      device_grad_sigma.data(),
      device_grad_color.data(),
      origins.size(),
      sigma.size());

  const std::vector<float> actual_sigma = device_grad_sigma.to_host();
  const std::vector<float> actual_color = device_grad_color.to_host();
  const float alpha = 1.0f - std::exp(-2.0f);
  const float expected_sigma = (1.0f + color[0] + color[1] + color[2]) * (1.0f - alpha);
  require_close(actual_sigma[0], expected_sigma, 2.0e-5f, "backward sigma gradient");
  require_close(actual_color[0], alpha, 2.0e-5f, "backward color r gradient");
  require_close(actual_color[1], alpha, 2.0e-5f, "backward color g gradient");
  require_close(actual_color[2], alpha, 2.0e-5f, "backward color b gradient");
}

void test_cuda_backward_negative_sigma_has_zero_gradient() {
  svo::BuildOptions build_options;
  build_options.max_depth = 0;
  const svo::Octree octree = svo::Octree::from_voxels_cpu({{0, 0, 0}}, build_options);
  const std::vector<glm::vec3> origins{{-1.0f, 0.5f, 0.5f}};
  const std::vector<glm::vec3> directions{{1.0f, 0.0f, 0.0f}};
  const std::vector<float> sigma{-1.0f};
  const std::vector<float> color{0.8f, 0.2f, 0.1f};
  const std::vector<glm::vec3> grad_rgb{{1.0f, 1.0f, 1.0f}};
  const std::vector<float> grad_opacity{1.0f};
  const std::vector<float> zeros_sigma{0.0f};
  const std::vector<float> zeros_color{0.0f, 0.0f, 0.0f};

  auto device_nodes = svo::DeviceBuffer<svo::NodeDescriptor>::from_host(octree.nodes(), svo::Device::CUDA);
  auto device_payload_indices =
      svo::DeviceBuffer<std::uint32_t>::from_host(octree.leaf_payload_indices(), svo::Device::CUDA);
  auto device_origins = svo::DeviceBuffer<glm::vec3>::from_host(origins, svo::Device::CUDA);
  auto device_directions = svo::DeviceBuffer<glm::vec3>::from_host(directions, svo::Device::CUDA);
  auto device_sigma = svo::DeviceBuffer<float>::from_host(sigma, svo::Device::CUDA);
  auto device_color = svo::DeviceBuffer<float>::from_host(color, svo::Device::CUDA);
  auto device_grad_rgb = svo::DeviceBuffer<glm::vec3>::from_host(grad_rgb, svo::Device::CUDA);
  auto device_grad_opacity = svo::DeviceBuffer<float>::from_host(grad_opacity, svo::Device::CUDA);
  auto device_grad_sigma = svo::DeviceBuffer<float>::from_host(zeros_sigma, svo::Device::CUDA);
  auto device_grad_color = svo::DeviceBuffer<float>::from_host(zeros_color, svo::Device::CUDA);

  svo::render_volume_backward_cuda(
      device_nodes.data(),
      device_nodes.size(),
      device_payload_indices.data(),
      device_payload_indices.size(),
      octree.max_depth(),
      octree.root_bounds(),
      device_origins.data(),
      device_directions.data(),
      device_sigma.data(),
      device_color.data(),
      device_grad_rgb.data(),
      device_grad_opacity.data(),
      device_grad_sigma.data(),
      device_grad_color.data(),
      origins.size(),
      sigma.size());

  const std::vector<float> actual_sigma = device_grad_sigma.to_host();
  const std::vector<float> actual_color = device_grad_color.to_host();
  require_close(actual_sigma[0], 0.0f, 1.0e-7f, "negative sigma gradient");
  require_close(actual_color[0], 0.0f, 1.0e-7f, "negative color r gradient");
  require_close(actual_color[1], 0.0f, 1.0e-7f, "negative color g gradient");
  require_close(actual_color[2], 0.0f, 1.0e-7f, "negative color b gradient");
}

void test_wide_cuda_backward_single_leaf_matches_analytic_gradient() {
  svo::BuildOptions build_options;
  build_options.max_depth = 0;
  build_options.branching = svo::BranchingMode::Wide4;
  const svo::Octree octree = svo::Octree::from_voxels_cpu({{0, 0, 0}}, build_options);
  const std::vector<glm::vec3> origins{{-1.0f, 0.5f, 0.5f}};
  const std::vector<glm::vec3> directions{{1.0f, 0.0f, 0.0f}};
  const std::vector<float> sigma{2.0f};
  const std::vector<float> color{0.8f, 0.2f, 0.1f};
  const std::vector<glm::vec3> grad_rgb{{1.0f, 1.0f, 1.0f}};
  const std::vector<float> grad_opacity{1.0f};
  const std::vector<float> zeros_sigma{0.0f};
  const std::vector<float> zeros_color{0.0f, 0.0f, 0.0f};

  auto device_nodes = svo::DeviceBuffer<svo::WideNodeDescriptor>::from_host(octree.wide_nodes(), svo::Device::CUDA);
  auto device_payload_indices =
      svo::DeviceBuffer<std::uint32_t>::from_host(octree.leaf_payload_indices(), svo::Device::CUDA);
  auto device_origins = svo::DeviceBuffer<glm::vec3>::from_host(origins, svo::Device::CUDA);
  auto device_directions = svo::DeviceBuffer<glm::vec3>::from_host(directions, svo::Device::CUDA);
  auto device_sigma = svo::DeviceBuffer<float>::from_host(sigma, svo::Device::CUDA);
  auto device_color = svo::DeviceBuffer<float>::from_host(color, svo::Device::CUDA);
  auto device_grad_rgb = svo::DeviceBuffer<glm::vec3>::from_host(grad_rgb, svo::Device::CUDA);
  auto device_grad_opacity = svo::DeviceBuffer<float>::from_host(grad_opacity, svo::Device::CUDA);
  auto device_grad_sigma = svo::DeviceBuffer<float>::from_host(zeros_sigma, svo::Device::CUDA);
  auto device_grad_color = svo::DeviceBuffer<float>::from_host(zeros_color, svo::Device::CUDA);

  svo::render_volume_backward_wide_cuda(
      device_nodes.data(),
      device_nodes.size(),
      device_payload_indices.data(),
      device_payload_indices.size(),
      octree.max_depth(),
      octree.root_bounds(),
      device_origins.data(),
      device_directions.data(),
      device_sigma.data(),
      device_color.data(),
      device_grad_rgb.data(),
      device_grad_opacity.data(),
      device_grad_sigma.data(),
      device_grad_color.data(),
      origins.size(),
      sigma.size());

  const std::vector<float> actual_sigma = device_grad_sigma.to_host();
  const std::vector<float> actual_color = device_grad_color.to_host();
  const float alpha = 1.0f - std::exp(-2.0f);
  const float expected_sigma = (1.0f + color[0] + color[1] + color[2]) * (1.0f - alpha);
  require_close(actual_sigma[0], expected_sigma, 2.0e-5f, "wide backward sigma gradient");
  require_close(actual_color[0], alpha, 2.0e-5f, "wide backward color r gradient");
  require_close(actual_color[1], alpha, 2.0e-5f, "wide backward color g gradient");
  require_close(actual_color[2], alpha, 2.0e-5f, "wide backward color b gradient");
}

}  // namespace

int main() {
  test_layout_and_strategy_parity_for_oblique_rays();
  test_layout_and_strategy_parity_through_voxel_corner();
  test_layout_and_strategy_parity_near_child_plane();
  test_cuda_matches_cpu_for_dense_tree();
  test_wide_cuda_matches_cpu();
  test_coarse_accelerated_render_matches_direct();
  test_macro_span_compositing();
  test_cuda_matches_cpu_for_sparse_tree_and_clipping();
  test_interval_forward_matches_direct_octree8();
  test_interval_forward_matches_direct_wide4();
  test_wide_axis_aligned_ray_on_stationary_plane();
  test_wide_axis_aligned_ray_below_stationary_plane();
  test_interval_forward_handles_more_than_fixed_segment_cache();
  test_interval_backward_matches_direct_octree8();
  test_interval_backward_matches_direct_wide4();
  test_interval_backward_matches_direct_with_early_stop_and_negative_sigma();
  test_interval_backward_matches_direct_empty_and_zero_rays();
  test_interval_backward_before_forward_fails_clearly();
  test_ray_color_consistency_uses_opacity_weights();
  test_cuda_backward_single_leaf_matches_analytic_gradient();
  test_cuda_backward_negative_sigma_has_zero_gradient();
  test_wide_cuda_backward_single_leaf_matches_analytic_gradient();
  return 0;
}
