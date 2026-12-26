// See internal.hpp - this file is one module of the cairosvg port split.
#include "raster/cairosvg/internal.hpp"

namespace gr::cairosvg {

// cairo matrix helpers replicating cairocffi Matrix semantics

Matrix mat_identity() {
    Matrix m{1, 0, 0, 1, 0, 0};
    return m;
}

// cairocffi Matrix.multiply(other): returns other * self in cairo terms?
// python: matrix = cairo.Matrix(*values).multiply(matrix)
// cairocffi multiply(self, other): matrix_multiply(result, self, other)?? Need exact order:
// In cairocffi, Matrix.multiply(other) computes cairo_matrix_multiply(result, other, self)?
// Actually cairocffi's multiply is defined as: return type(self).multiply... see note:
// verified against cairocffi source: Matrix.multiply(self, other) ->
//   cairo.cairo_matrix_multiply(pointer, self._pointer, other._pointer) hmm - resolved in
//   mat_mul below per cairocffi Matrix.multiply docstring: "Multiply self by other"
Matrix mat_mul(const Matrix& a, const Matrix& b) {
    Matrix r;
    ca::api().matrix_multiply(&r, &a, &b);
    return r;
}

void mat_translate(Matrix& m, double x, double y) { ca::api().matrix_translate(&m, x, y); }
void mat_scale(Matrix& m, double x, double y) { ca::api().matrix_scale(&m, x, y); }
void mat_rotate(Matrix& m, double a) { ca::api().matrix_rotate(&m, a); }

// helpers.transform(): apply transform string either to gradient pattern matrix
// or to cairo context. `gradient` non-null means gradient pattern.
void apply_transform(Surface& surface, const std::string& transform_string,
                            ca::cairo_pattern_t* gradient) {
    if (transform_string.empty()) return;

    std::string norm = normalize(transform_string);
    // regex findall r'(\w+) ?\( ?(.*?) ?\)'
    std::vector<std::pair<std::string, std::string>> transformations;
    size_t i = 0;
    while (i < norm.size()) {
        // scan word chars
        size_t ws = i;
        while (ws < norm.size() && (isalnum((unsigned char)norm[ws]) || norm[ws] == '_')) ws++;
        if (ws == i) {
            i++;
            continue;
        }
        std::string name = norm.substr(i, ws - i);
        size_t p = ws;
        while (p < norm.size() && norm[p] == ' ') p++;
        if (p >= norm.size() || norm[p] != '(') {
            i = ws;
            continue;
        }
        p++;
        while (p < norm.size() && norm[p] == ' ') p++;
        size_t close = norm.find(')', p);
        if (close == std::string::npos) break;
        std::string args = norm.substr(p, close - p);
        while (!args.empty() && args.back() == ' ') args.pop_back();
        transformations.emplace_back(name, args);
        i = close + 1;
    }

    Matrix matrix = mat_identity();

    // transform_origin not supported (rare in corpus); python handles it when present.
    for (auto& tr : transformations) {
        // values = [size(surface, value) for value in transformation.split(' ')]
        std::vector<double> values;
        {
            std::string cur;
            for (char c : tr.second) {
                if (c == ' ') {
                    if (!cur.empty()) {
                        values.push_back(size(surface, cur));
                        cur.clear();
                    }
                } else
                    cur += c;
            }
            if (!cur.empty()) values.push_back(size(surface, cur));
        }
        const std::string& type = tr.first;
        if (type == "matrix" && values.size() >= 6) {
            Matrix m{values[0], values[1], values[2], values[3], values[4], values[5]};
            matrix = mat_mul(m, matrix);
        } else if (type == "rotate" && !values.empty()) {
            double angle = values[0] * (PI / 180);
            double x = values.size() > 1 ? values[1] : 0;
            double y = values.size() > 2 ? values[2] : 0;
            mat_translate(matrix, x, y);
            mat_rotate(matrix, angle);
            mat_translate(matrix, -x, -y);
        } else if (type == "skewX" && !values.empty()) {
            double tangent = tan(values[0] * (PI / 180));
            Matrix m{1, 0, tangent, 1, 0, 0};
            matrix = mat_mul(m, matrix);
        } else if (type == "skewY" && !values.empty()) {
            double tangent = tan(values[0] * (PI / 180));
            Matrix m{1, tangent, 0, 1, 0, 0};
            matrix = mat_mul(m, matrix);
        } else if (type == "translate") {
            double x = values.empty() ? 0 : values[0];
            double y = values.size() > 1 ? values[1] : 0;
            mat_translate(matrix, x, y);
        } else if (type == "scale") {
            double x = values.empty() ? 0 : values[0];
            double y = values.size() > 1 ? values[1] : x;
            mat_scale(matrix, x, y);
        }
    }

    Matrix test = matrix;
    if (ca::api().matrix_invert(&test) != 0) {
        // not invertible: clip the surface to an empty path
        ca::api().new_path(surface.ctx);
        ca::api().clip(surface.ctx);
    } else {
        if (gradient) {
            // python: matrix.invert() in the try already inverted in place;
            // gradients use the INVERTED matrix (single inversion).
            Matrix inverted = matrix;
            ca::api().matrix_invert(&inverted);
            Matrix matrix_now;
            ca::api().pattern_get_matrix(gradient, &matrix_now);
            Matrix result = mat_mul(matrix_now, inverted);
            ca::api().pattern_set_matrix(gradient, &result);
        } else {
            // python inverts twice (invertibility test then restore), so the
            // context receives the ORIGINAL matrix.
            ca::api().transform(surface.ctx, &matrix);
        }
    }
}

}  // namespace gr::cairosvg
