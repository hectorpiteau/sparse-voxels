#include "benchmark_common.hpp"

#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace {

template <typename T>
void write_values(std::ofstream& output, const std::vector<T>& values) {
  output.write(reinterpret_cast<const char*>(values.data()),
      static_cast<std::streamsize>(values.size() * sizeof(T)));
}

void write_rays(const std::filesystem::path& path, const std::vector<glm::vec3>& origins,
    const std::vector<glm::vec3>& directions) {
  static_assert(sizeof(glm::vec3) == 3 * sizeof(float));
  std::ofstream output(path, std::ios::binary);
  output.exceptions(std::ios::badbit | std::ios::failbit);
  write_values(output, origins);
  write_values(output, directions);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    throw std::runtime_error("usage: fixtures LEGO.svo OUTPUT_DIR");
  }
  const auto lego = svo::load_svo(argv[1]);
  const std::filesystem::path directory(argv[2]);
  std::filesystem::create_directories(directory);
  svo_bench::BenchmarkConfig config;
  config.scene = "sparse_random";
  config.grid_size = 256;
  config.density = 0.0035;
  auto sparse = svo_bench::build_tree(svo_bench::make_scene(config), config, "octree8");
  std::vector<float> sigma;
  std::vector<float> color;
  svo_bench::make_payloads(sparse, sigma, color);
  svo::save_svo((directory / "sparse256.svo").string(), {std::move(sparse), {}});
  std::ofstream payloads(directory / "sparse256.payloads.f32", std::ios::binary);
  payloads.exceptions(std::ios::badbit | std::ios::failbit);
  write_values(payloads, sigma);
  write_values(payloads, color);

  std::vector<glm::vec3> origins;
  std::vector<glm::vec3> directions;
  constexpr std::size_t ray_count = 65536;
  svo_bench::make_rays(ray_count, config.seed, origins, directions);
  write_rays(directory / "sparse256.rays.f32", origins, directions);
  svo_bench::make_rays_for_bounds(ray_count, config.seed, lego.tree.root_bounds(), origins, directions);
  write_rays(directory / "lego.rays.f32", origins, directions);
}
