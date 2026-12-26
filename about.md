# SVG Converter

This mod allows you to import **.svg files as objects**.
Press Ctrl+I in the editor to choose a file, then open the menu, and press Import.

Two engines are included. The Exact engine (Windows only, default) re-synthesizes input SVGs as exact vector primitive arrangements (arcs, circles, slopes, gradient overlays) instead of triangulated raster outlines. The Legacy engine (the original raster-tracing pipeline) is the only one available on Android, and can be selected on Windows with the Engine selector in the import menu.

## Important to know

This mod is on beta, if you see any errors dm me to @pacoweb. in discord or create an issue on the repository, but please read this first!

* Complex files can produce very large object counts or fail to reconstruct. Real-world optimized icons generally import fine, but pathological inputs exist. Do not dm me for those.

* The generated objects are a werid for the game because of really small scales, **NEVER rotate or use rotate triggers. Scale triggers also break.** Scale in editor works as long as is not too small. Moves and move triggers work fine (although the amount of objects can cause lag).

* This mod generates a lot of objects, and it will create 1:1 colors. If your file has 700 colors, that's 700 new colors in your level!

* Don't skip the editor while generating! the process will stop and creates even more colors.

* Gradients are approximated as flat-color pieces, not true gradients.

* Maximum of 50.000 objects.

## Credits

Mod by Hexagon80 and Sync

* [Editor Tab](mod:alphalaneous.editortab_api) - used for button in mobile

Logo (and button sprite) taken from: [svgrepo](https://www.svgrepo.com/svg/374110/svg)
Copyright (c) vscode-icons
Licensed under the **MIT License**
