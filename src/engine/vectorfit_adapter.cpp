// Port of vectorfit_adapter.py - integration between the vectorfit
// reconstruction pipeline and the public engine.

#include "vectorfit_adapter.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <sstream>
#include <stdexcept>

namespace {
struct StageTimer {
    const char* name;
    std::chrono::steady_clock::time_point t0;
    explicit StageTimer(const char* n) : name(n), t0(std::chrono::steady_clock::now()) {}
    ~StageTimer() {
        if (std::getenv("GR_PROFILE")) {
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[profile] %-32s %9.1f ms\n", name, ms);
        }
    }
};
}  // namespace

#include "vectorfit/fit/accuracy_fit.hpp"
#include "vectorfit/fit/geometry_refine.hpp"
#include "vectorfit/gradient_fit.hpp"
#include "vectorfit/scene/gradient_scene.hpp"
#include "vectorfit/fit/local_refine.hpp"
#include "vectorfit/scene/mask_resolve.hpp"
#include "vectorfit/recreate.hpp"

namespace gr {

namespace {

constexpr const char* HREFNS = "{http://www.w3.org/1999/xlink}href";

std::string svg_use() { return xml::svg_tag("use"); }

xml::ElementPtr xml_root(const std::string& source) {
    std::string trimmed = source;
    auto pos = trimmed.find_first_not_of(" \t\n\r");
    if (pos != std::string::npos && trimmed[pos] == '<') return xml::parse(source);
    return xml::parse_file(source);
}

std::string remove_prefix(const std::string& s, const std::string& prefix) {
    if (s.compare(0, prefix.size(), prefix) == 0) return s.substr(prefix.size());
    return s;
}

std::string f12(double v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.12g", v);
    return buf;
}

std::vector<xml::Element*> uses_of(const xml::ElementPtr& root) {
    return root->iter(svg_use());
}

DiagValue::Map stats_map(std::initializer_list<std::pair<const std::string, DiagValue>> items) {
    DiagValue::Map m;
    for (auto& kv : items) m[kv.first] = kv.second;
    return m;
}

DiagValue::Map rim_map(const vf::RimStats& s) {
    return stats_map({{"candidates", s.candidates}, {"added", s.added}});
}
DiagValue::Map thin_map(const vf::ThinStats& s) {
    return stats_map({{"targets", s.targets}, {"optimized", s.optimized}, {"moves", s.moves}});
}
DiagValue::Map expand_map(const vf::ExpandStats& s) {
    return stats_map({{"pieces", s.pieces},
                      {"moves", s.moves},
                      {"passes", s.passes},
                      {"improved", s.improved},
                      {"initial_iou", s.initial_iou},
                      {"final_iou", s.final_iou}});
}
DiagValue::Map seam_map(const vf::SeamStats& s) {
    return stats_map({{"pieces", s.pieces},
                      {"targets", s.targets},
                      {"candidates", s.candidates},
                      {"moves", s.moves},
                      {"improved", s.improved},
                      {"initial_iou", s.initial_iou},
                      {"final_iou", s.final_iou}});
}
DiagValue::Map polish_map(const vf::PolishStats& s) {
    return stats_map({{"pieces", s.pieces},
                      {"moves", s.moves},
                      {"passes", s.passes},
                      {"improved", s.improved},
                      {"reverted", s.reverted},
                      {"initial_iou", s.initial_iou},
                      {"final_iou", s.final_iou}});
}
DiagValue::Map prune_map(const vf::PruneStats& s) {
    return stats_map({{"initial_pieces", s.initial_pieces},
                      {"removed", s.removed},
                      {"pruned", s.pruned},
                      {"remaining_pieces", s.remaining_pieces},
                      {"lattice_iou", s.lattice_iou},
                      {"lattice_cell_area", s.lattice_cell_area}});
}
DiagValue::Map quality_map(const vf::ShapeQuality& q) {
    return stats_map({{"missing_component_count", q.missing_component_count},
                      {"missing_component_area", q.missing_component_area},
                      {"largest_missing_component", q.largest_missing_component},
                      {"extra_component_count", q.extra_component_count},
                      {"extra_component_area", q.extra_component_area},
                      {"largest_extra_component", q.largest_extra_component},
                      {"unintended_hole_count", q.unintended_hole_count},
                      {"unintended_hole_area", q.unintended_hole_area},
                      {"deep_artifact_component_count", q.deep_artifact_component_count},
                      {"boundary_deviation_mean", q.boundary_deviation_mean},
                      {"boundary_deviation_p95", q.boundary_deviation_p95},
                      {"boundary_deviation_max", q.boundary_deviation_max}});
}
DiagValue::Map composite_map(const vf::CompositeMetrics& c) {
    DiagValue::Map m;
    m["points"] = c.points;
    m["mae"] = c.mae;
    m["channel_mae"] =
        DiagValue::List{c.channel_mae[0], c.channel_mae[1], c.channel_mae[2], c.channel_mae[3]};
    m["rmse"] = c.rmse;
    m["channel_rmse"] =
        DiagValue::List{c.channel_rmse[0], c.channel_rmse[1], c.channel_rmse[2], c.channel_rmse[3]};
    m["max_abs_error"] = c.max_abs_error;
    m["alpha_mae"] = c.alpha_mae;
    m["coverage_error"] = c.coverage_error;
    m["mean_alpha_error"] = c.mean_alpha_error;
    return m;
}

// remove overlay layers that analytic vector compositing proves harmful
std::vector<std::string> remove_harmful_gradient_overlays(const xml::ElementPtr& root,
                                                          const std::vector<vf::PaintedShape>& painted_shapes,
                                                          std::map<std::string, int>* counts) {
    std::vector<std::string> removed;
    while (true) {
        std::vector<xml::Element*> uses;
        for (xml::Element* use : uses_of(root)) {
            std::string layer = use->get("data-layer", "");
            std::string prim = use->get("data-primitive", "");
            if (layer == "gradient-overlay" || prim.find("gradient") != std::string::npos) uses.push_back(use);
        }
        if (uses.empty()) break;
        auto current = vf::composite_metrics(painted_shapes, root);
        if (!current) break;
        double current_mae = current->mae;
        xml::Element* harmful = nullptr;
        for (xml::Element* candidate : uses) {
            xml::ElementPtr trial = root->deepcopy();
            auto trial_uses = uses_of(trial);
            auto root_uses = uses_of(root);
            size_t index = 0;
            for (; index < root_uses.size(); ++index)
                if (root_uses[index] == candidate) break;
            if (index >= trial_uses.size()) continue;
            trial_uses[index]->set("opacity", "0");
            auto metrics = vf::composite_metrics(painted_shapes, trial);
            if (metrics && metrics->mae < current_mae - 1e-7) {
                harmful = candidate;
                break;
            }
        }
        if (!harmful) break;
        xml::Element* parent = nullptr;
        for (xml::Element* node : root->iter()) {
            for (auto& child : node->children)
                if (child.get() == harmful) {
                    parent = node;
                    break;
                }
            if (parent) break;
        }
        if (!parent) break;
        xml::ElementPtr harmful_ptr;
        for (auto& child : parent->children)
            if (child.get() == harmful) {
                harmful_ptr = child;
                break;
            }
        if (!harmful_ptr) break;
        parent->remove(harmful_ptr);
        std::string href_fallback = remove_prefix(harmful->get(HREFNS, "#"), "#");
        std::string name = remove_prefix(harmful->get("data-primitive", href_fallback), "primitive-");
        if (counts) {
            auto it = counts->find(name);
            if (it != counts->end() && it->second > 0) {
                it->second -= 1;
                if (it->second == 0) counts->erase(it);
            }
        }
        removed.push_back(name);
    }
    return removed;
}

}  // namespace

std::vector<PrimitiveInstance> annotate_and_extract(const xml::ElementPtr& root, const Mat3& coordinate_scale) {
    std::map<xml::Element*, Mat3> world_by_id;
    std::map<xml::Element*, std::pair<std::string, double>> styles;

    std::function<void(xml::Element*, const Mat3&, const std::string&, double)> walk =
        [&](xml::Element* node, const Mat3& matrix, const std::string& fill, double opacity) {
            Mat3 world_matrix = matrix * vf::parse_transform(node->get("transform", ""));
            std::string node_fill = node->get("fill", fill);
            double node_opacity = opacity;
            try {
                node_opacity = std::stod(node->get("opacity", "1")) * opacity;
            } catch (const std::invalid_argument&) {
                node_opacity = opacity;
            } catch (const std::out_of_range&) {
                node_opacity = opacity;
            }
            if (node->tag == svg_use()) {
                world_by_id[node] = world_matrix;
                styles[node] = {node_fill, node_opacity};
            }
            for (auto& child : node->children) {
                if (child->tag != xml::svg_tag("defs")) walk(child.get(), world_matrix, node_fill, node_opacity);
            }
        };
    walk(root.get(), Mat3::identity(), "#000000", 1.0);

    std::vector<PrimitiveInstance> instances;
    Mat3 inverse_scale = coordinate_scale.inverse();
    for (xml::Element* use : uses_of(root)) {
        std::string name = use->get("data-primitive", "");
        if (name.empty()) name = remove_prefix(use->get(HREFNS, "#"), "#");
        if (name.empty() || !use->has("transform")) continue;
        Mat3 world = world_by_id.count(use) ? world_by_id[use] : vf::parse_transform(use->get("transform", ""));
        auto style_it = styles.find(use);
        std::string fill = "#000000";
        double opacity = 1.0;
        if (style_it != styles.end()) {
            fill = style_it->second.first;
            opacity = style_it->second.second;
        }
        std::string primitive = remove_prefix(name, "primitive-");
        use->set("data-primitive", primitive);
        use->set("data-matrix", vf::matrix_text(world));
        use->set("data-x", f12(world(0, 2)));
        use->set("data-y", f12(world(1, 2)));
        double wx = std::hypot(world(0, 0), world(1, 0));
        double wy = std::hypot(world(0, 1), world(1, 1));
        use->set("data-width", f12(wx));
        use->set("data-height", f12(wy));
        use->set("data-color", fill.empty() ? "#000000" : fill);
        use->set("data-source", use->get("data-source", "vectorfit"));
        Mat3 raster_matrix = inverse_scale * world;
        PrimitiveInstance instance;
        instance.primitive = primitive;
        instance.matrix = raster_matrix;
        instance.color = fill.empty() ? "#000000" : fill;
        instance.z_index = (int)instances.size();
        instance.source = use->get("data-source", "vectorfit");
        instance.metadata["opacity"] = opacity;
        instances.push_back(instance);
    }
    return instances;
}

void rename_primitive_ids(const xml::ElementPtr& root) {
    std::map<std::string, std::string> renamed;
    for (xml::Element* defs : root->iter(xml::svg_tag("defs"))) {
        for (auto& shape : defs->children) {
            auto old = shape->get("id");
            if (old && old->compare(0, 10, "primitive-") != 0) {
                std::string nw = "primitive-" + *old;
                shape->set("id", nw);
                renamed["#" + *old] = "#" + nw;
            }
        }
    }
    for (xml::Element* use : uses_of(root)) {
        auto href = use->get(HREFNS);
        if (href && renamed.count(*href)) use->set(HREFNS, renamed[*href]);
    }
}

RecreateVectorResult recreate_vector(const std::string& input_svg, const AnalyzedSVG& analyzed,
                                     const QualitySettings& settings) {
    RecreateVectorResult out;
    xml::ElementPtr root;
    {
        StageTimer t("resolve_inverted_masks");
        root = vf::resolve_inverted_masks(xml_root(input_svg));
    }
    double tolerance = settings.vector_tolerance;
    std::vector<vf::PaintedShape> painted_shapes;
    try {
        StageTimer t("parse_painted_scene");
        painted_shapes = vf::parse_painted_scene(root).shapes;
    } catch (...) {
        painted_shapes = {};
    }
    bool has_gradient = false;
    for (auto& shape : painted_shapes)
        if (shape.paint_kind == "gradient") has_gradient = true;
    if (has_gradient) {
        StageTimer tgrad("direct_gradient_reconstruct");
        auto direct = vf::direct_gradient_reconstruct(root, painted_shapes);
        if (direct) {
            xml::ElementPtr fitted = direct->first;
            std::map<std::string, int> counts = direct->second;
            std::vector<std::string> removed_overlays =
                remove_harmful_gradient_overlays(fitted, painted_shapes, &counts);
            rename_primitive_ids(fitted);
            out.instances = annotate_and_extract(fitted, analyzed.coordinate_scale);
            auto composite = vf::composite_metrics(painted_shapes, fitted);
            geom::Geometry source_geom = vf::source_geometry(root);
            auto validation_metrics = vf::vector_validation_metrics(source_geom, fitted);
            Diagnostics& diagnostics = out.diagnostics;
            diagnostics["repair_tiles"] = 0;
            diagnostics["geometric_validation"] = "direct-vector";
            diagnostics["gradient_validation"] = "analytic-vector-quadrature";
            diagnostics["gradient_fit"] = "direct-layered";
            DiagValue::List removed_list;
            for (auto& r : removed_overlays) removed_list.push_back(r);
            diagnostics["removed_harmful_gradient_overlays"] = removed_list;
            if (composite) {
                diagnostics["gradient_composite"] = composite_map(*composite);
                if (validation_metrics) validation_metrics->color_iou = std::max(0.0, 1.0 - composite->mae);
            }
            out.svg = xml::tostring(*fitted);
            out.counts = counts;
            out.validation = validation_metrics;
            return out;
        }
    }
    int generation_budget = std::max(600, settings.max_primitives);
    vf::RecreateResult result = [&] {
        StageTimer t("recreate");
        return vf::recreate(root, tolerance, false, generation_budget, 512, "vector", nullptr);
    }();
    xml::ElementPtr fitted = result.root;
    out.counts = result.counts;

    Diagnostics& diagnostics = out.diagnostics;
    diagnostics["repair_tiles"] = 0;
    diagnostics["geometric_validation"] = "direct-vector";
    std::optional<ValidationMetrics> validation_metrics;
    try {
        geom::Geometry source_geom = [&] {
            StageTimer t("source_geometry");
            return vf::source_geometry(root);
        }();
        auto initial = [&] {
            StageTimer t("geometric_metrics(initial)");
            return vf::geometric_metrics(source_geom, fitted);
        }();
        if (initial) {
            diagnostics["initial_geometric_iou"] = std::get<0>(*initial);
            diagnostics["initial_missing_fraction"] = std::get<1>(*initial);
            diagnostics["initial_extra_fraction"] = std::get<2>(*initial);
        }
        if (analyzed.color_masks.size() <= 1) {
            int preferred = std::min(settings.preferred_primitives, settings.max_primitives);
            auto prune_result = [&] {
                StageTimer t("prune_redundant");
                return vf::prune_redundant(fitted, source_geom, settings.accuracy_target, preferred, 0.0003);
            }();
            fitted = prune_result.first;
            diagnostics["geometric_prune"] = prune_map(prune_result.second);
            if (settings.preset == "high" && settings.max_primitives >= 300) {
                std::vector<std::string> box;
                {
                    std::string vb = root->get("viewBox", "");
                    for (auto& c : vb)
                        if (c == ',') c = ' ';
                    std::istringstream iss(vb);
                    std::string tok;
                    while (iss >> tok) box.push_back(tok);
                }
                double span = 256 * std::sqrt(2.0);
                if (box.size() == 4) {
                    try {
                        double w = std::stod(box[2]), h = std::stod(box[3]);
                        span = std::sqrt(w * w + h * h);
                    } catch (...) {
                    }
                }
                double contour_tolerance = span > 0 ? tolerance * span / (256 * std::sqrt(2.0)) : tolerance;
                auto rim_result = vf::reinforce_curved_rims(fitted, source_geom, contour_tolerance,
                                                            settings.max_primitives);
                fitted = rim_result.first;
                diagnostics["curved_rim_reinforcement"] = rim_map(rim_result.second);
                auto polish_result = vf::polish_transforms(fitted, source_geom, 2, 3000, true);
                fitted = polish_result.first;
                diagnostics["transform_polish"] = polish_map(polish_result.second);
                auto seam_result = vf::expand_seams(fitted, source_geom, 2);
                fitted = seam_result.first;
                diagnostics["seam_expansion"] = expand_map(seam_result.second);
                auto final_polish = vf::polish_transforms(fitted, source_geom, 1, 3000, true);
                fitted = final_polish.first;
                diagnostics["final_transform_polish"] = polish_map(final_polish.second);
                DiagValue::List deep_stats;
                for (int i = 0; i < 3; ++i) {
                    auto deep = vf::close_deep_seams(fitted, source_geom, 32, 2e-7, 2e-7);
                    fitted = deep.first;
                    deep_stats.push_back(seam_map(deep.second));
                    if (!deep.second.moves) break;
                }
                auto post_seam = vf::expand_seams(fitted, source_geom, 1);
                fitted = post_seam.first;
                diagnostics["post_deep_seam_expansion"] = expand_map(post_seam.second);
                for (int i = 0; i < 2; ++i) {
                    auto deep = vf::close_deep_seams(fitted, source_geom, 32, 2e-7, 2e-7);
                    fitted = deep.first;
                    deep_stats.push_back(seam_map(deep.second));
                    if (!deep.second.moves) break;
                }
                auto current = vf::geometric_metrics(source_geom, fitted);
                double slack = 0.0;
                if (current) slack = std::max(0.0, std::get<0>(*current) - settings.accuracy_target);
                double artifact_iou_budget = std::min(2e-5, std::max(2e-7, 0.1 * slack));
                for (int i = 0; i < 3; ++i) {
                    auto deep = vf::close_deep_seams(fitted, source_geom, 32, artifact_iou_budget,
                                                     std::min(1e-5, artifact_iou_budget));
                    fitted = deep.first;
                    deep_stats.push_back(seam_map(deep.second));
                    if (!deep.second.moves) break;
                }
                diagnostics["deep_seam_closure"] = deep_stats;
                DiagValue::List thin_stats;
                for (int i = 0; i < 2; ++i) {
                    auto thin = vf::refine_thin_artifacts(fitted, source_geom);
                    fitted = thin.first;
                    thin_stats.push_back(thin_map(thin.second));
                    if (!thin.second.moves) break;
                }
                diagnostics["thin_artifact_refinement"] = thin_stats;
            }
        }
        auto final = vf::geometric_metrics(source_geom, fitted);
        if (final) {
            diagnostics["geometric_iou"] = std::get<0>(*final);
            diagnostics["missing_fraction"] = std::get<1>(*final);
            diagnostics["extra_fraction"] = std::get<2>(*final);
            diagnostics["repaired_color_iou"] = std::get<0>(*final);
            validation_metrics = [&] {
                StageTimer t("vector_validation_metrics");
                return vf::vector_validation_metrics(source_geom, fitted);
            }();
            auto quality = vf::shape_quality_metrics(source_geom, fitted);
            if (quality) diagnostics["shape_quality"] = quality_map(*quality);
        }
    } catch (const std::exception& error) {
        diagnostics["geometric_validation_error"] = std::string(error.what());
    }

    rename_primitive_ids(fitted);
    out.instances = annotate_and_extract(fitted, analyzed.coordinate_scale);
    out.svg = xml::tostring(*fitted);
    out.validation = validation_metrics;
    return out;
}

}  // namespace gr
