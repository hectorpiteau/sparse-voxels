#include "extract.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>

#include <glm/geometric.hpp>

namespace {

using sparse_surface::Mesh;
using sparse_surface::RadialField;
using sparse_surface::Search;
using Vec = glm::dvec3;
using Clock = std::chrono::steady_clock;

template <typename Number>
Number parse(std::string_view text) {
  Number result{};
  const auto end = text.data() + text.size();
  const auto parsed = std::from_chars(text.data(), end, result);
  if (parsed.ec != std::errc{} || parsed.ptr != end || !std::isfinite(result)) {
    throw std::invalid_argument("invalid number: " + std::string(text));
  }
  return result;
}

Search parse_search(std::string_view text) {
  if (text == "sparse") {
    return Search::Sparse;
  }
  if (text == "dense") {
    return Search::Dense;
  }
  throw std::invalid_argument("search must be sparse or dense");
}

std::filesystem::path obj_destination(std::filesystem::path path) {
  if (path == "-") {
    return path;
  }
  if (std::filesystem::is_symlink(path)) {
    path = std::filesystem::canonical(path);
  }
  if (const auto status = std::filesystem::status(path);
      std::filesystem::exists(status) && !std::filesystem::is_regular_file(status)) {
    throw std::invalid_argument("OBJ output must be a regular file: " + path.string());
  }
  return path;
}

void write_obj(const std::filesystem::path& path, const Mesh& mesh) {
  namespace fs = std::filesystem;
  const auto status = fs::status(path);
  std::random_device random;
  fs::path directory;
  fs::path staged;
  // Use the destination filesystem for the final rename and reserve the
  // staging directory exclusively so concurrent exports get separate files.
  for (int attempt = 0; attempt < 16; ++attempt) {
    directory = path.parent_path() / (".svo-surface-" + std::to_string(random()));
    staged = directory / "surface.obj";
    if (fs::create_directory(directory)) {
      break;
    }
    if (attempt == 15) {
      throw std::runtime_error("could not reserve an OBJ staging directory: " + path.string());
    }
  }
  const auto cleanup = [&] {
    std::error_code error;
    fs::remove(staged, error);
    fs::remove(directory, error);
  };
  try {
    fs::permissions(directory, fs::perms::owner_all);
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(staged);
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (const auto& point : mesh.vertices) {
      out << "v " << point.x << ' ' << point.y << ' ' << point.z << '\n';
    }
    for (const auto& triangle : mesh.triangles) {
      out << "f " << triangle[0] + 1 << ' ' << triangle[1] + 1 << ' ' << triangle[2] + 1 << '\n';
    }
    out.close();
    if (fs::is_regular_file(status)) {
      fs::permissions(staged, status.permissions() & fs::perms::all);
    }
    fs::rename(staged, path);
  } catch (const std::ios_base::failure&) {
    cleanup();
    throw std::runtime_error("failed to write OBJ: " + path.string());
  } catch (...) {
    cleanup();
    throw;
  }
  cleanup();
}

double edge_distance_squared(Vec a, Vec b) {
  const Vec edge = b - a;
  const double u = std::clamp(-glm::dot(a, edge) / glm::dot(edge, edge), 0.0, 1.0);
  const Vec closest = a + u * edge;
  return glm::dot(closest, closest);
}

// Distance range to the analytic center over the entire triangle.
std::array<double, 2> radius_range(Vec a, Vec b, Vec c) {
  double min_squared = std::min({edge_distance_squared(a, b), edge_distance_squared(b, c),
                                 edge_distance_squared(c, a)});
  const double max_squared = std::max({glm::dot(a, a), glm::dot(b, b), glm::dot(c, c)});
  const Vec normal = glm::cross(b - a, c - a);
  const Vec projection = normal * (glm::dot(normal, a) / glm::dot(normal, normal));
  if (glm::dot(glm::cross(b - a, projection - a), normal) >= 0.0 &&
      glm::dot(glm::cross(c - b, projection - b), normal) >= 0.0 &&
      glm::dot(glm::cross(a - c, projection - c), normal) >= 0.0) {
    min_squared = std::min(min_squared, glm::dot(projection, projection));
  }
  return {std::sqrt(min_squared), std::sqrt(max_squared)};
}

double max_radial_error(const Mesh& mesh, const RadialField& field) {
  const auto error_at_radius = [&](double radius) {
    const double delta = radius - field.radius;
    const double value = field.half_thickness > 0.0 ? std::abs(delta) - field.half_thickness : delta;
    return std::abs(value - field.isovalue);
  };
  double maximum = 0.0;
  for (const auto& face : mesh.triangles) {
    const auto [near, far] = radius_range(mesh.vertices[face[0]] - field.center,
                                         mesh.vertices[face[1]] - field.center,
                                         mesh.vertices[face[2]] - field.center);
    maximum = std::max({maximum, error_at_radius(near), error_at_radius(far)});
    if (field.half_thickness > 0.0 && near < field.radius && far > field.radius) {
      maximum = std::max(maximum, error_at_radius(field.radius));
    }
  }
  return maximum;
}

double elapsed_ms(Clock::time_point since) {
  return std::chrono::duration<double, std::milli>(Clock::now() - since).count();
}

void print_metrics(const Mesh& mesh, double mesh_ms, double load_ms, Search search,
                   const RadialField* field) {
  std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
            << "{\"mesh_ms\":" << mesh_ms << ",\"load_ms\":" << load_ms
            << ",\"vertices\":" << mesh.vertices.size() << ",\"triangles\":" << mesh.triangles.size()
            << ",\"samples\":" << mesh.samples << ",\"cells\":" << mesh.cells
            << ",\"pruned_blocks\":" << mesh.pruned_blocks
            << ",\"mixed_depth_cells\":";
  if (field == nullptr && search == Search::Sparse) {
    // Only sparse density search tracks source tile depths.
    std::cout << mesh.mixed_depth_cells;
  } else {
    std::cout << "null";
  }
  std::cout << ",\"max_surface_error_world\":";
  if (field != nullptr && !mesh.triangles.empty()) {
    std::cout << max_radial_error(mesh, *field);
  } else {
    std::cout << "null";
  }
  std::cout << "}\n";
}

void emit(const std::filesystem::path& output, const Mesh& mesh, double mesh_ms, double load_ms, Search search,
          const RadialField* field = nullptr) {
  if (output != "-") {
    write_obj(output, mesh);
  }
  print_metrics(mesh, mesh_ms, load_ms, search, field);
}

void usage(std::ostream& out) {
  out << "Usage:\n"
      << "  svo_sparse_surface sphere|shell RESOLUTION ISOVALUE sparse|dense OUTPUT.obj|-\n"
      << "  svo_sparse_surface density INPUT.svo ARRAY ISOVALUE BACKGROUND sparse|dense OUTPUT.obj|-\n"
      << "Use - to print metrics without writing an OBJ.\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
      usage(std::cout);
      return 0;
    }
    const std::string_view kind = argc > 1 ? argv[1] : "";
    if (argc == 6 && (kind == "sphere" || kind == "shell")) {
      RadialField field;
      field.resolution = parse<int>(argv[2]);
      field.isovalue = parse<double>(argv[3]);
      field.half_thickness = kind == "shell" ? 0.071 : 0.0;
      const Search search = parse_search(argv[4]);
      const auto output = obj_destination(argv[5]);
      const auto start = Clock::now();
      const auto mesh = sparse_surface::extract_radial(field, search);
      emit(output, mesh, elapsed_ms(start), 0.0, search, &field);
    } else if (argc == 8 && kind == "density") {
      const auto isovalue = parse<double>(argv[4]);
      const auto background = parse<double>(argv[5]);
      const Search search = parse_search(argv[6]);
      const auto output = obj_destination(argv[7]);
      if (output != "-" && std::filesystem::exists(output) &&
          std::filesystem::equivalent(argv[2], output)) {
        throw std::invalid_argument("the input scene and OBJ output refer to the same file");
      }
      const auto load_start = Clock::now();
      const auto scene = svo::load_svo(argv[2]);
      const double load_ms = elapsed_ms(load_start);
      const auto start = Clock::now();
      const auto mesh = sparse_surface::extract_density(scene, argv[3], isovalue, background, search);
      emit(output, mesh, elapsed_ms(start), load_ms, search);
    } else {
      usage(std::cerr);
      return 2;
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
