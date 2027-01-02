#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 2 ]; then
    echo "Usage: bash packaging/build_ffmpeg.sh OUTPUT_DIR OPENSSL_ROOT" >&2
    exit 2
fi

output="$1"
openssl_root="$2"
if [ -e "$output" ]; then
    echo "Output already exists: $output" >&2
    exit 1
fi
work="$(mktemp -d "${TMPDIR:-/tmp}/ptz-ffmpeg.XXXXXXXX")"
prefix="$work/prefix"
mkdir -p "$prefix"

curl --fail --location --retry 3 \
    https://ffmpeg.org/releases/ffmpeg-9.1.tar.xz -o "$work/ffmpeg.tar.xz"
curl --fail --location --retry 3 \
    https://github.com/Haivision/srt/archive/refs/tags/v1.5.7.tar.gz -o "$work/srt.tar.gz"
if command -v sha256sum >/dev/null 2>&1; then
    checksum=sha256sum
else
    checksum=shasum
fi
if [ "$checksum" = shasum ]; then
    printf '%s  %s\n' \
        1a4d394ae63d190a526cd052eb4415c156b5c5e2df37efab41a7de0b8fde2433 "$work/ffmpeg.tar.xz" \
        017cd1e437ef2073a4dd10ddf7b55e86bc3d6ebac0393d13bd22f6a57055d32b "$work/srt.tar.gz" | shasum -a 256 -c -
else
    printf '%s  %s\n' \
        1a4d394ae63d190a526cd052eb4415c156b5c5e2df37efab41a7de0b8fde2433 "$work/ffmpeg.tar.xz" \
        017cd1e437ef2073a4dd10ddf7b55e86bc3d6ebac0393d13bd22f6a57055d32b "$work/srt.tar.gz" | sha256sum -c -
fi

tar -xf "$work/ffmpeg.tar.xz" -C "$work"
tar -xzf "$work/srt.tar.gz" -C "$work"
export PKG_CONFIG_PATH="$prefix/lib/pkgconfig:$openssl_root/lib/pkgconfig"
cuda_options=()
case "$(uname -s)" in
    MINGW*|UCRT*)
        curl --fail --location --retry 3 \
            https://codeload.github.com/FFmpeg/nv-codec-headers/tar.gz/refs/tags/n12.1.14.0 \
            -o "$work/nv-codec-headers.tar.gz"
        printf '%s  %s\n' \
            2fefaa227d2a3b4170797796425a59d1dd2ed5fd231db9b4244468ba327acd0b \
            "$work/nv-codec-headers.tar.gz" | sha256sum -c -
        tar -xzf "$work/nv-codec-headers.tar.gz" -C "$work"
        make -C "$work/nv-codec-headers-n12.1.14.0" PREFIX="$prefix" install
        cuda_options=(
            --enable-ffnvcodec --enable-cuda --enable-cuda-llvm --enable-nvdec
            --enable-hwaccel=h264_nvdec,hevc_nvdec
            --enable-filter=scale_cuda,hwdownload
            --nvccflags=-O2\ --cuda-gpu-arch=sm_52
        )
        ;;
esac
cmake -S "$work/srt-1.5.7" -B "$work/srt-build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$prefix" \
    -DOPENSSL_ROOT_DIR="$openssl_root" \
    -DENABLE_SHARED=ON -DENABLE_STATIC=OFF -DENABLE_APPS=OFF
cmake --build "$work/srt-build" --parallel 4
cmake --install "$work/srt-build"

(
    cd "$work/ffmpeg-9.1"
    # Bash 3.2 treats an empty array as unset under nounset.
    ./configure \
        --prefix="$prefix" \
        --extra-cflags="-I$prefix/include" \
        --extra-ldflags="-L$prefix/lib" \
        --disable-everything --disable-autodetect --disable-doc --disable-debug \
        --disable-ffplay --disable-ffprobe --enable-shared --disable-static \
        --enable-network --enable-libsrt \
        --enable-protocol=file,pipe,udp,tcp,rtmp,rtp,libsrt \
        --enable-demuxer=mpegts,flv,sdp,concat,rtsp \
        --enable-muxer=image2pipe,mpegts \
        --enable-decoder=h264,hevc --enable-encoder=ppm \
        --enable-parser=h264,hevc --enable-filter=format,scale \
        "${cuda_options[@]+"${cuda_options[@]}"}"
    make -j4
    make install
)

case "$(uname -s)" in
    Darwin)
        python3 packaging/bundle_macos_ffmpeg.py \
            --prefix "$prefix" --openssl-prefix "$openssl_root" --output "$output"
        openssl_license="$openssl_root/LICENSE.txt"
        ;;
    Linux)
        mkdir -p "$output"
        cp "$prefix/bin/ffmpeg" "$output/ffmpeg"
        for library in "$prefix"/lib/libav*.so.* "$prefix"/lib/libsw*.so.* "$prefix"/lib/libsrt.so.*; do
            cp -L "$library" "$output/"
        done
        openssl_lib="$(pkg-config --variable=libdir openssl)"
        cp -L "$openssl_lib/libssl.so.3" "$openssl_lib/libcrypto.so.3" "$output/"
        openssl_license=/usr/share/doc/libssl-dev/copyright
        ;;
    MINGW*|UCRT*)
        mkdir -p "$output"
        cp "$prefix/bin/ffmpeg.exe" "$output/"
        cp "$prefix"/bin/*.dll "$output/"
        export PATH="$output:$prefix/bin:$openssl_root/bin:$PATH"
        for round in 1 2 3 4 5; do
            for binary in "$output"/*.dll "$output/ffmpeg.exe"; do
                ldd "$binary"
            done > "$work/dependencies.txt"
            if grep -q 'not found' "$work/dependencies.txt"; then
                echo "A required FFmpeg DLL was not found" >&2
                exit 1
            fi
            awk '/=> \/ucrt64\/bin\// {print $3}' "$work/dependencies.txt" |
                while IFS= read -r library; do cp -n "$library" "$output/"; done
        done
        openssl_license="$openssl_root/share/licenses/openssl/LICENSE"
        ;;
    *)
        echo "Unsupported build platform" >&2
        exit 1
        ;;
esac

mkdir -p "$output/licenses" "$output/source"
cp "$work/ffmpeg-9.1/COPYING.LGPLv2.1" "$output/licenses/FFmpeg-LGPL-2.1.txt"
cp "$work/srt-1.5.7/LICENSE" "$output/licenses/SRT-MPL-2.0.txt"
cp "$openssl_license" "$output/licenses/OpenSSL.txt"
cp "$work/ffmpeg.tar.xz" "$output/source/ffmpeg-9.1.tar.xz"
cp "$work/srt.tar.gz" "$output/source/srt-1.5.7.tar.gz"
if [ -f "$work/nv-codec-headers.tar.gz" ]; then
    cp "$work/nv-codec-headers.tar.gz" "$output/source/nv-codec-headers-n12.1.14.0.tar.gz"
    mkdir -p "$output/licenses/nv-codec-headers"
    cp "$work"/nv-codec-headers-n12.1.14.0/include/ffnvcodec/*.h \
        "$output/licenses/nv-codec-headers/"
fi
cp packaging/build_ffmpeg.sh packaging/bundle_macos_ffmpeg.py "$output/source/"
