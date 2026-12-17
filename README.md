# subsmith

Desktop app that turns a video into timed, translated subtitles.

Give it a file, pick a source and target language, and it produces an SRT plus the
artifacts needed to revise it later. Speech recognition runs locally with
faster-whisper. Translation goes to any OpenAI-compatible endpoint.

Status: pre-alpha. The product spec and the design are maintained by the maintainer
outside this repository, so what is still unfinished is not advertised here. This
repository holds the code, the tests and the contract that runs them.

- Python 3.14, PySide6 (Qt widgets), faster-whisper, ffmpeg
- Windows and Linux. macOS is out of scope until asked for.
- MIT licensed. Bundled ffmpeg is a decode-only LGPL build. The desktop archive also carries
  the PyPI `av` wheel's own libx264 and libx265 libraries, which faster-whisper's decode path
  links in and which are GPL-only.

## Layout

- `src/subsmith/` the application, one package per stage
- `src/subsmith/languages/` one module per language, named by its BCP 47 tag
- `tests/` the suite, named after the behaviour it protects
- `AGENTS.md` build, test and ownership rules
- `CONTRIBUTING.md` how to land a change
- `make check` the contract: typecheck, lint, tests

## Developing

```
scripts/install-hooks.sh   # once per clone: enforce Conventional Commits
make check     # 0 pass, 1 fail, 3 tooling missing
make fmt       # rewrite formatting
```

Commits are Conventional Commits, versions are SemVer. See `CONTRIBUTING.md`.

## NixOS

The flake exposes the package per system and a NixOS module. Follow the system's nixpkgs
so the package builds against the same evaluation as the rest of the system:

```nix
{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    subsmith = {
      url = "github:anthonyma94/subsmith";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = { self, nixpkgs, subsmith, ... }: {
    nixosConfigurations.forge = nixpkgs.lib.nixosSystem {
      system = "x86_64-linux";
      modules = [
        ./configuration.nix
        subsmith.nixosModules.default
        { programs.subsmith.enable = true; }
      ];
    };
  };
}
```

`programs.subsmith.package` overrides the package, for example to use a build from another
flake input.
