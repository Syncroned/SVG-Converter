#pragma once

#include <Geode/Geode.hpp>
#include <correct.hpp>
#include <asp/fs.hpp>
#include <svg.hpp>

// hexagon80's original raster-tracing pipeline, revived for android (where the
// bit-exact engine cannot run) and as an alternative backend on windows.
// Everything lives in svg::legacy so it cannot collide with the exact engine's
// frontend types.

using BoostPoint = boost::geometry::model::d2::point_xy<double>;
using BoostRing = boost::geometry::model::ring<BoostPoint>;
using BoostPolygon = boost::geometry::model::polygon<BoostPoint>;
using BoostMultiPolygon = boost::geometry::model::multi_polygon<BoostPolygon>;

namespace svg::legacy {

// If simplier than cubic will be 0
struct Curve {
    cocos2d::CCPoint p0;
    cocos2d::CCPoint p1;
    cocos2d::CCPoint p2;
    cocos2d::CCPoint p3;
};

struct Path {
    std::vector<Curve> curves;
    std::vector<cocos2d::CCPoint> points;

    bool closed;

    void simplify(float threshold);
    void pointify(double roughness);

    Path() = default;
    Path(std::vector<cocos2d::CCPoint> p) : points(p), closed(true) {};
    Path(std::vector<cocos2d::CCPoint> p, bool closed) : points(p), closed(closed) {};
};

// Based on Allium's Ramer-Douglas-Peucker algorithm
void simplifyPoints(std::vector<cocos2d::CCPoint>& points, float threshold);

struct Shape {
    std::vector<Path> paths;
    unsigned int fillColor;
    unsigned int strokeColor;
    float strokeWidth;
    bool hasStroke;
    bool hasFill;

    BoostMultiPolygon BuildMultiPolygon(float detail);
};

struct SVG {
    std::vector<Shape> shapes;
};

struct ParseOptions {
    bool ignoreStroke = false;
};

struct Parser {
    asp::fs::Path file;
    ParseOptions config;

    geode::Result<SVG> Parse();
};

struct RenderOptions {
    float quality = 50.f;
    cocos2d::CCPoint position = {0.f, 0.f};
};

struct Renderer {
    SVG svg;

    RenderOptions config;

    std::vector<svg::ObjCommand> ToPlace;

    std::unordered_set<uint32_t> usedColors;

    BoostMultiPolygon Mpoly;

    svg::RenderResult RenderSVG();

    std::vector<std::array<cocos2d::CCPoint, 3>> TriangulatePolygon(BoostPolygon& poly);

    void RenderFill(Path& path, int colorKey);

    void RenderTriangle(std::array<cocos2d::CCPoint, 3>& pts, int colorKey);

    void RenderStroke(Path& path, float strokeWidth, int colorKey);

    uint32_t NewColor(cocos2d::_ccColor3B color);

    // Unpacks a nanosvg color, packed 0xAABBGGRR
    static cocos2d::ccColor4B UnpackColor(unsigned int color);

    static float MiterExtension(const cocos2d::CCPoint& dir0, const cocos2d::CCPoint& dir1, float halfWidth);

    static float AngleTo(cocos2d::CCPoint const& a, cocos2d::CCPoint const& b);
};

} // namespace svg::legacy
