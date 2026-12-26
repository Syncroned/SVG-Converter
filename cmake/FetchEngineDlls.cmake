# Fetches the engine's PyPI-sourced runtime dlls at configure time.
#
# The engine replicates numpy/scipy/shapely floating-point behavior bitwise,
# so the runtime MUST use the exact binaries shipped in the pinned PyPI
# wheels -- rebuilding from source or substituting versions breaks the
# bit-exactness validation. Wheels are immutable artifacts; both the wheel
# and every extracted dll are verified by sha256 against the validated
# pinset, and any mismatch is a hard error.
#
# The MSYS2 cairo-stack dlls fall in two groups. Thirteen packages match
# versions currently in the MSYS2 repo byte-for-byte and are fetched below;
# note MSYS2 prunes old versions aggressively, so these pins will eventually
# rot -- when that happens the affected dlls must join the second group.
# Six dlls (fontconfig, glib2, harfbuzz, expat, libffi, xz) are versions
# already pruned everywhere upstream; they are committed in resources/dlls
# as preserved artifacts of the validation.

# artifact pins: wheel url + sha256, and per-dll member path + sha256
set(PYPIDLL_NUMPY_URL "https://files.pythonhosted.org/packages/fa/22/4cc31a62a6c7b74a8730e31a4274c5dc80e005751e277a2ce38e675e4923/numpy-2.4.4-cp314-cp314-win_amd64.whl")
set(PYPIDLL_NUMPY_WHL_SHA256 "715d1c092715954784bc79e1174fc2a90093dc4dc84ea15eb14dad8abdcdeb74")
set(PYPIDLL_SCIPY_URL "https://files.pythonhosted.org/packages/4b/39/f0e8ea762a764a9dc52aa7dabcfad51a354819de1f0d4652b6a1122424d6/scipy-1.17.1-cp314-cp314-win_amd64.whl")
set(PYPIDLL_SCIPY_WHL_SHA256 "3877ac408e14da24a6196de0ddcace62092bfc12a83823e92e49e40747e52c19")
set(PYPIDLL_SHAPELY_URL "https://files.pythonhosted.org/packages/0a/c1/b3acc1c764dff7e47485dd47fc7ff5fdc230257f02006fec049bf2b9449c/shapely-2.2.0-cp314-cp314-win_amd64.whl")
set(PYPIDLL_SHAPELY_WHL_SHA256 "48dd1d961391f314ab7fa8812c86ca2a727bee2bdca1478730eacaea007da18e")

# member-in-wheel|output-name|sha256  per artifact
set(PYPIDLL_NUMPY_MEMBERS
    "numpy.libs/libscipy_openblas64_-63c857e738469261263c764a36be9436.dll|libscipy_openblas64_-63c857e738469261263c764a36be9436.dll|63c857e738469261263c764a36be9436ebdeaa272e340a828f42047a97131080")
set(PYPIDLL_SCIPY_MEMBERS
    "scipy.libs/libscipy_openblas-64eda39e79589aedb16f58e5547eb599.dll|libscipy_openblas-64eda39e79589aedb16f58e5547eb599.dll|64eda39e79589aedb16f58e5547eb599f0b5855505d56b9d40022e2eee354a0b")
set(PYPIDLL_SHAPELY_MEMBERS
    "shapely.libs/geos-bf067cd6ff74ee0ad5f3ff52c7ef08c9.dll|geos-bf067cd6ff74ee0ad5f3ff52c7ef08c9.dll|0948bdb5c70b82e5055b55e9419b78d68372b1d0ec877277fa6e79276f6299b9"
    "shapely.libs/geos_c-6dd9fd915eef8a7928285416bef1e666.dll|geos_c-6dd9fd915eef8a7928285416bef1e666.dll|6e65985b30831761887de3217853a720147626b18cb41668cd2bdc43d1bcded1"
    "shapely.libs/msvcp140-0fa7eb792d3fbcf2233e4ea47e9144b9.dll|msvcp140-0fa7eb792d3fbcf2233e4ea47e9144b9.dll|0fa7eb792d3fbcf2233e4ea47e9144b9b1309ba8ed5d4731a72fffa8f4f556d6")

# brotli
set(MSYS2_BROTLI_URL "https://repo.msys2.org/mingw/ucrt64/mingw-w64-ucrt-x86_64-brotli-1.1.0-4-any.pkg.tar.zst")
set(MSYS2_BROTLI_PKG_SHA256 "4875678e96e780b7310720892613b5ad626003c483954f72451675ae0136973a")
set(MSYS2_BROTLI_MEMBERS "ucrt64/bin/libbrotlicommon.dll|libbrotlicommon.dll|d1b3876c373a8d28e4464b041d53ac003a5c67e2b37db3a4daafe023cb292d51" "ucrt64/bin/libbrotlidec.dll|libbrotlidec.dll|46713275af60f374f76059eddf2ff6e4347db8f6c6723c9404682d1197367448")
# bzip2
set(MSYS2_BZIP2_URL "https://repo.msys2.org/mingw/ucrt64/mingw-w64-ucrt-x86_64-bzip2-1.0.8-3-any.pkg.tar.zst")
set(MSYS2_BZIP2_PKG_SHA256 "932da2c63b23e6a4448757eb36fb198a9e51121874408270afe2c91bada513c7")
set(MSYS2_BZIP2_MEMBERS "ucrt64/bin/libbz2-1.dll|libbz2-1.dll|669a4bf9266d5f020e843aa5fd75b93ce8ebde27014d5ac466a8b3cf39d8aba7")
# cairo
set(MSYS2_CAIRO_URL "https://repo.msys2.org/mingw/ucrt64/mingw-w64-ucrt-x86_64-cairo-1.18.4-1-any.pkg.tar.zst")
set(MSYS2_CAIRO_PKG_SHA256 "a853b1347e9d7aa53b59ece5a05899179ba87903dfb457da18bf9eb8f5febcd2")
set(MSYS2_CAIRO_MEMBERS "ucrt64/bin/libcairo-2.dll|libcairo-2.dll|8ac18d2ed9daa80f3f145018e2045996e5739d974d87796dd88976b1c13a7091")
# freetype
set(MSYS2_FREETYPE_URL "https://repo.msys2.org/mingw/ucrt64/mingw-w64-ucrt-x86_64-freetype-2.13.3-1-any.pkg.tar.zst")
set(MSYS2_FREETYPE_PKG_SHA256 "22e29f6011988e15a27160d91592f9e2fff98d89bd0686d7bab8ad21c5eb2d10")
set(MSYS2_FREETYPE_MEMBERS "ucrt64/bin/libfreetype-6.dll|libfreetype-6.dll|168e6577690ba7b4bf4c0fddeeda9ac73abe59800f39f7129520b37f5c3e1e28")
# gettext-runtime
set(MSYS2_GETTEXT_RUNTIME_URL "https://repo.msys2.org/mingw/ucrt64/mingw-w64-ucrt-x86_64-gettext-runtime-0.24-1-any.pkg.tar.zst")
set(MSYS2_GETTEXT_RUNTIME_PKG_SHA256 "7aacdf1ad85d7f00ccd146dd33668f5b3b995794bbd7b962cbc1dd0ba7bd9e0f")
set(MSYS2_GETTEXT_RUNTIME_MEMBERS "ucrt64/bin/libintl-8.dll|libintl-8.dll|9f42debe2c04dcaa98ea0176f00979e96f3e999b0c755d6385c6073aba3120e6")
# graphite2
set(MSYS2_GRAPHITE2_URL "https://repo.msys2.org/mingw/ucrt64/mingw-w64-ucrt-x86_64-graphite2-1.3.14-3-any.pkg.tar.zst")
set(MSYS2_GRAPHITE2_PKG_SHA256 "ca588a4635c06bd8caba7b56c3a0df5cd5da874d193aa64766394c3e0e447c95")
set(MSYS2_GRAPHITE2_MEMBERS "ucrt64/bin/libgraphite2.dll|libgraphite2.dll|d19e2587db996cc44799bc22bd9f7a1fda91427aa4cb63bb581da485acff66e0")
# libiconv
set(MSYS2_LIBICONV_URL "https://repo.msys2.org/mingw/ucrt64/mingw-w64-ucrt-x86_64-libiconv-1.18-1-any.pkg.tar.zst")
set(MSYS2_LIBICONV_PKG_SHA256 "6b875c9ea05969cd4d802c1fc68edd158c269447e8dbf1baee02dec28603e74c")
set(MSYS2_LIBICONV_MEMBERS "ucrt64/bin/libiconv-2.dll|libiconv-2.dll|b37d1b4acab5310c4e4f6e2a961d146454ff740d943724a68fa3cebc85deb7cd")
# libpng
set(MSYS2_LIBPNG_URL "https://repo.msys2.org/mingw/ucrt64/mingw-w64-ucrt-x86_64-libpng-1.6.47-1-any.pkg.tar.zst")
set(MSYS2_LIBPNG_PKG_SHA256 "e3e87dc5cee9792680af3e6e2018548cc1094c1ab376d0d26375d73584b5c313")
set(MSYS2_LIBPNG_MEMBERS "ucrt64/bin/libpng16-16.dll|libpng16-16.dll|547646d051dd8ee6ac95f845b98a921b931fe454243661f03f941d8cf333bc5f")
# libxml2
set(MSYS2_LIBXML2_URL "https://repo.msys2.org/mingw/ucrt64/mingw-w64-ucrt-x86_64-libxml2-2.12.10-1-any.pkg.tar.zst")
set(MSYS2_LIBXML2_PKG_SHA256 "9696273f7dca159adc74603967ce63e4b06b1f289d9c3bb93aaf2b8794c09aee")
set(MSYS2_LIBXML2_MEMBERS "ucrt64/bin/libxml2-2.dll|libxml2-2.dll|60d6290310e5903e7565b36adb5b04132cbd7a1ff4d5257322e9ddd7e7b1b919")
# pcre2
set(MSYS2_PCRE2_URL "https://repo.msys2.org/mingw/ucrt64/mingw-w64-ucrt-x86_64-pcre2-10.45-1-any.pkg.tar.zst")
set(MSYS2_PCRE2_PKG_SHA256 "b0de33b7d34c4736ffc8aa5fd25960da494a34bbd1e51ca5ae03601fdd8deab6")
set(MSYS2_PCRE2_MEMBERS "ucrt64/bin/libpcre2-8-0.dll|libpcre2-8-0.dll|b2f9c37c347d4a0f87c7b21bed28c66d95add7bfbb4821e84a10a70619fe856d")
# pixman
set(MSYS2_PIXMAN_URL "https://repo.msys2.org/mingw/ucrt64/mingw-w64-ucrt-x86_64-pixman-0.44.2-1-any.pkg.tar.zst")
set(MSYS2_PIXMAN_PKG_SHA256 "f3d403883aa9fea965bfe7e7fe41bc7546bd6cbaab756233672aa97c0ee1823e")
set(MSYS2_PIXMAN_MEMBERS "ucrt64/bin/libpixman-1-0.dll|libpixman-1-0.dll|c05a3c5d9ae281cb8066d1e4675d4c93bd21cd5b45414f546b1dd491ca620eae")
# zlib
set(MSYS2_ZLIB_URL "https://repo.msys2.org/mingw/ucrt64/mingw-w64-ucrt-x86_64-zlib-1.3.1-1-any.pkg.tar.zst")
set(MSYS2_ZLIB_PKG_SHA256 "b0288e983af4d3f949976f4f226249eb20119f7b1bfd3d1beee943b2baca28fb")
set(MSYS2_ZLIB_MEMBERS "ucrt64/bin/zlib1.dll|zlib1.dll|1dc85208162ee57fe97e892bb5160fe9588903992995f90adc3a3a358dac6fc6")
# zstd
set(MSYS2_ZSTD_URL "https://repo.msys2.org/mingw/ucrt64/mingw-w64-ucrt-x86_64-zstd-1.5.7-1-any.pkg.tar.zst")
set(MSYS2_ZSTD_PKG_SHA256 "a05acb75b5f31d1dc27727662c6b60e6cd822fbb1b74261610ff3011de6fadc8")
set(MSYS2_ZSTD_MEMBERS "ucrt64/bin/libzstd.dll|libzstd.dll|a25427164f8775046eb8ce488d7d08842c3b33224c5817d4c0c3628b5b588129")

# fetch_one_wheel(<outdir> <url> <whl-sha256> <members...>)
# downloads (cached in CMAKE_BINARY_DIR), extracts, copies members into
# outdir, verifies every output dll by sha256
function(fetch_one_wheel outdir url whl_sha256)
    string(REGEX MATCH "[^/]+$" whl_file "${url}")
    set(cache "${CMAKE_BINARY_DIR}/.dllcache")
    file(MAKE_DIRECTORY "${cache}")
    set(whl_path "${cache}/${whl_file}")

    # check whether every member already exists with the right hash; if so
    # nothing needs downloading at all
    set(all_present TRUE)
    foreach(spec IN LISTS ARGN)
        string(REPLACE "|" ";" parts "${spec}")
        list(GET parts 1 outname)
        list(GET parts 2 dll_sha256)
        if(EXISTS "${outdir}/${outname}")
            file(SHA256 "${outdir}/${outname}" have)
            if(NOT have STREQUAL dll_sha256)
                set(all_present FALSE)
            endif()
        else()
            set(all_present FALSE)
        endif()
    endforeach()
    if(all_present)
        return()
    endif()

    if(NOT EXISTS "${whl_path}")
        message(STATUS "fetching ${whl_file} (pinned, hash-verified)")
        file(DOWNLOAD "${url}" "${whl_path}"
             EXPECTED_HASH "SHA256=${whl_sha256}"
             SHOW_PROGRESS
             STATUS dl_status)
        list(GET dl_status 0 dl_code)
        if(NOT dl_code EQUAL 0)
            file(REMOVE "${whl_path}")
            message(FATAL_ERROR "download failed for ${whl_file}: ${dl_status}")
        endif()
    else()
        file(SHA256 "${whl_path}" whl_have)
        if(NOT whl_have STREQUAL whl_sha256)
            file(REMOVE "${whl_path}")
            message(FATAL_ERROR "cached ${whl_file} hash mismatch; deleted, re-run configure")
        endif()
    endif()

    set(xdir "${cache}/x-${whl_file}")
    file(REMOVE_RECURSE "${xdir}")
    file(ARCHIVE_EXTRACT INPUT "${whl_path}" DESTINATION "${xdir}")

    foreach(spec IN LISTS ARGN)
        string(REPLACE "|" ";" parts "${spec}")
        list(GET parts 0 member)
        list(GET parts 1 outname)
        list(GET parts 2 dll_sha256)
        if(NOT EXISTS "${xdir}/${member}")
            message(FATAL_ERROR "${member} missing in ${whl_file} - pin or upstream layout changed")
        endif()
        file(SHA256 "${xdir}/${member}" member_have)
        if(NOT member_have STREQUAL dll_sha256)
            message(FATAL_ERROR
                "${outname} sha256 mismatch: got ${member_have}, expected ${dll_sha256}. "
                "the engine's bit-exactness validation depends on the exact pinned binary")
        endif()
        file(COPY_FILE "${xdir}/${member}" "${outdir}/${outname}" ONLY_IF_DIFFERENT)
    endforeach()
    file(REMOVE_RECURSE "${xdir}")
endfunction()

function(fetch_engine_dlls outdir)
    file(MAKE_DIRECTORY "${outdir}")
    fetch_one_wheel("${outdir}" "${PYPIDLL_NUMPY_URL}" "${PYPIDLL_NUMPY_WHL_SHA256}" ${PYPIDLL_NUMPY_MEMBERS})
    fetch_one_wheel("${outdir}" "${PYPIDLL_SCIPY_URL}" "${PYPIDLL_SCIPY_WHL_SHA256}" ${PYPIDLL_SCIPY_MEMBERS})
    fetch_one_wheel("${outdir}" "${PYPIDLL_SHAPELY_URL}" "${PYPIDLL_SHAPELY_WHL_SHA256}" ${PYPIDLL_SHAPELY_MEMBERS})

    # MSYS2 packages: same fetch-extract-verify mechanics, the wheels are
    # just zip archives and the msys2 pkgs are tar.zst archives -- cmake's
    # archive extraction handles both transparently
    foreach(pkg IN ITEMS CAIRO FREETYPE PIXMAN LIBPNG ZLIB PCRE2 GETTEXT_RUNTIME LIBICONV BROTLI BZIP2 ZSTD LIBXML2 GRAPHITE2)
        fetch_one_wheel("${outdir}" "${MSYS2_${pkg}_URL}" "${MSYS2_${pkg}_PKG_SHA256}" ${MSYS2_${pkg}_MEMBERS})
    endforeach()
endfunction()
