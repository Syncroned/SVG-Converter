# SVG Converter

![Mod Version](https://api.geode-sdk.org/v1/mods/hexagon80.svg-converter/status_badge?stat=version)
![Downloads](https://api.geode-sdk.org/v1/mods/hexagon80.svg-converter/status_badge?stat=downloads)
![GD Version](https://api.geode-sdk.org/v1/mods/hexagon80.svg-converter/status_badge?stat=gd_version)
![Geode Version](https://api.geode-sdk.org/v1/mods/hexagon80.svg-converter/status_badge?stat=geode_version)

This is a Geometry Dash Mod made with [Geode SDK](https://github.com/geode-sdk/geode) that imports `.svg` files to the game as objects.

Input SVGs are re-synthesized as exact vector primitive arrangements (arcs, circles, slopes, gradient overlays) instead of triangulated raster outlines, which is what makes clean object-level reconstruction of real-world icons practical.

![Screenshot 1](images/screenshot-1.png)

![Screenshot 2](images/screenshot-2.png)

## Bundled runtime DLLs: please read before mirroring

The engine reproduces the floating-point behavior of its Python reference implementation (a private project) bit-for-bit, and that guarantee depends on the *exact* runtime binaries it was validated against, not just the same library names. `resources/dlls` is therefore managed as pinned, hash-verified artifacts:

* **Fetched automatically at build time** (no action needed): the OpenBLAS/GEOS support libraries and most of the cairo stack are downloaded from pinned PyPI wheels (numpy/scipy/shapely) and pinned MSYS2 packages by `cmake/FetchEngineDlls.cmake`, with SHA-256 verification at every layer. You need network access on first configure only.
* **Shipped in this repository, irreplaceable upstream**: six cairo-stack DLLs (`libfontconfig-1`, `libglib-2.0-0`, `libharfbuzz-0`, `libexpat-1`, `libffi-8`, `liblzma-5`) cannot be downloaded from the internet *at any price or patience*: MSYS2 is a rolling-release distro that prunes superseded package versions from every mirror, operates no historical snapshot service, and rebuilding the same source does not reproduce the same bytes. These exact builds are required for bit-exact rendering parity, so they are preserved in the repo itself. Treat them as immutable fixtures: do not "update", replace, or strip them, and keep a backup copy outside the repo: if they are lost, they are gone for good.

## Copyright notice

* [Geode SDK: BSL 1.0](https://github.com/geode-sdk/geode/blob/main/LICENSE.txt)
* [Editor Tab API by Alphalaneous](https://github.com/Alphalaneous/EditorTab-API)
* [lunasvg: MIT](https://github.com/sammycage/lunasvg/blob/master/LICENSE)
* [plutovg: MIT](https://github.com/sammycage/plutovg/blob/master/LICENSE)
* [lodepng: zlib](https://github.com/lvandeve/lodepng/blob/master/LICENSE)
* [Qhull: custom (Qhull)](https://github.com/qhull/qhull/blob/master/COPYING.txt)
* [xss: CC0](https://github.com/stbrumme/xss)
* [Boost: BSL 1.0](https://www.boost.org/LICENSE_1_0.txt)
* [nanosvg: zlib](https://github.com/memononen/nanosvg/blob/master/LICENSE.txt)
* [earcut.hpp: ISC](https://github.com/mapbox/earcut.hpp/blob/master/LICENSE)
* [Anti-Grain Geometry 2.4: unrestricted with notice](http://www.antigrain.com/license/index.html)
* [cairo: LGPL 2.1 / MPL 1.1](https://gitlab.freedesktop.org/cairo/cairo/-/blob/master/COPYING)
* [GEOS: LGPL 2.1](https://github.com/libgeos/geos/blob/main/COPYING)
* [OpenBLAS: 3-Clause BSD](https://github.com/OpenMathLib/OpenBLAS/blob/develop/LICENSE)
