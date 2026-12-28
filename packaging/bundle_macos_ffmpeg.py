import argparse
import shutil
import subprocess
from pathlib import Path


def dependencies(path):
    output = subprocess.check_output(["otool", "-L", str(path)], text=True)
    return [
        line.strip().split(" (compatibility version", 1)[0]
        for line in output.splitlines()[1:]
    ]


def bundle(prefix, openssl_prefix, output):
    prefix = prefix.resolve()
    openssl_prefix = openssl_prefix.resolve()
    output.mkdir(parents=True, exist_ok=False)
    pending = [(prefix / "bin" / "ffmpeg", "ffmpeg")]
    copied = {}
    while pending:
        source, name = pending.pop()
        source = source.resolve(strict=True)
        if name in copied:
            if copied[name] != source:
                raise RuntimeError(f"Bibliotheksname ist nicht eindeutig: {name}")
            continue
        copied[name] = source
        target = output / name
        shutil.copy2(source, target)
        changes = []
        for dependency in dependencies(source):
            if dependency.startswith(("/usr/lib/", "/System/Library/")):
                continue
            if dependency.startswith("@rpath/"):
                library = prefix / "lib" / Path(dependency).name
            else:
                library = Path(dependency)
            resolved = library.resolve(strict=True)
            if not (resolved.is_relative_to(prefix) or resolved.is_relative_to(openssl_prefix)):
                raise RuntimeError(f"Nicht unterstützte FFmpeg-Abhängigkeit: {dependency}")
            library_name = Path(dependency).name
            if resolved == source:
                continue
            pending.append((resolved, library_name))
            changes.extend(("-change", dependency, f"@loader_path/{library_name}"))
        if name.endswith(".dylib"):
            changes.extend(("-id", f"@loader_path/{name}"))
        if changes:
            subprocess.run(["install_name_tool", *changes, str(target)], check=True)
    for name in copied:
        subprocess.run(["codesign", "--force", "--sign", "-", str(output / name)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--openssl-prefix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bundle(args.prefix, args.openssl_prefix, args.output)
