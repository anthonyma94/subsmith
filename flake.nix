{
  description = "subsmith: turn a video into timed, translated subtitles";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    pyproject-nix = {
      url = "github:pyproject-nix/pyproject.nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    uv2nix = {
      url = "github:pyproject-nix/uv2nix";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    pyproject-build-systems = {
      url = "github:pyproject-nix/build-system-pkgs";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.uv2nix.follows = "uv2nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      pyproject-nix,
      uv2nix,
      pyproject-build-systems,
    }:
    let
      inherit (nixpkgs) lib;
      systems = [ "x86_64-linux" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});

      workspace = uv2nix.lib.workspace.loadWorkspace { workspaceRoot = ./.; };

      # The release pin carries the archive version, its tag URL and its sha256 together.
      # The release workflow rewrites the file after publishing the archive.
      release = builtins.fromJSON (builtins.readFile ./packaging/release-archive.json);
      version = release.version;

      pythonSetFor =
        pkgs:
        let
          python = pkgs.python314;
          pythonBase = pkgs.callPackage pyproject-nix.build.packages { inherit python; };
          hacks = pkgs.callPackage pyproject-nix.build.hacks { };
        in
        pythonBase.overrideScope (
          lib.composeManyExtensions [
            pyproject-build-systems.overlays.wheel
            (workspace.mkPyprojectOverlay { sourcePreference = "wheel"; })
            (
              final: prev:
              {
                # hatchling's editable backend imports editables, which uv does not lock
                # because it is a build-system dependency.
                editables = (hacks.nixpkgsPrebuilt {
                  from = pkgs.python314.pkgs.editables;
                  prev = {
                    nativeBuildInputs = [ final.pyprojectHook ];
                    passthru = { };
                  };
                }).overrideAttrs (old: {
                  installPhase = (old.installPhase or "") + ''
                    mkdir -p $out/nix-support
                    echo "addToSearchPath NIX_PYPROJECT_PYTHONPATH \"$out/${python.sitePackages}\"" >> $out/nix-support/setup-hook
                  '';
                });
                hatchling = prev.hatchling.overrideAttrs (old: {
                  passthru = (old.passthru or { }) // {
                    dependencies = (old.passthru.dependencies or { }) // {
                      editables = [ ];
                    };
                  };
                });
                # PySide6's split PyPI wheels link against sibling wheels whose
                # libraries autoPatchelf cannot see; use the nixpkgs package instead.
                pyside6 = (hacks.nixpkgsPrebuilt {
                  from = pkgs.python314.pkgs.pyside6;
                  prev = prev.pyside6;
                }).overrideAttrs (old: {
                  passthru = (old.passthru or { }) // {
                    dependencies = { shiboken6 = [ ]; };
                  };
                });
                shiboken6 = (hacks.nixpkgsPrebuilt {
                  from = pkgs.python314.pkgs.shiboken6;
                  prev = prev.shiboken6;
                }).overrideAttrs (old: {
                  passthru = (old.passthru or { }) // {
                    dependencies = { };
                  };
                });
              }
            )
          ]
        );

      packageFor =
        pkgs:
        let
          glibc = pkgs.glibc;
          subsmith = pkgs.stdenvNoCC.mkDerivation {
            pname = "subsmith";
            inherit version;
            src = pkgs.fetchurl {
              inherit (release) url;
              hash = release.sha256;
            };
            nativeBuildInputs = [
              pkgs.makeWrapper
              pkgs.patchelf
              # CTranslate2 finds the NVIDIA driver's libcuda.so.1 by dlopen(), which only
              # consults RUNPATH, so every bundled ELF needs /run/opengl-driver/lib: the
              # setup hook adds it in fixup. On NixOS that directory is the only place the
              # driver's libraries live, and LD_LIBRARY_PATH is not the user's to set.
              pkgs.autoAddDriverRunpath
            ];
            dontStrip = true;
            installPhase = ''
              runHook preInstall
              mkdir -p $out/libexec/subsmith $out/libexec/subsmith/bin
              cp -r _internal subsmith-cli $out/libexec/subsmith/
              chmod -R u+w $out/libexec/subsmith
              # The Ubuntu-built executables name the system loader; point them at nix glibc
              # and let the libraries bundled beside each one win the lookup.
              patchelf --set-interpreter ${glibc.out}/lib64/ld-linux-x86-64.so.2 \
                --set-rpath '$ORIGIN/_internal:${glibc.out}/lib' \
                $out/libexec/subsmith/subsmith-cli
              for binary in _internal/ffmpeg _internal/ffprobe; do
                patchelf --set-interpreter ${glibc.out}/lib64/ld-linux-x86-64.so.2 \
                  --set-rpath '$ORIGIN:${glibc.out}/lib' \
                  $out/libexec/subsmith/$binary
              done
              # autoAddDriverRunpath prepends the driver directory as
              # "<driver>/lib:$origRpath". An ELF that shipped with no RUNPATH would get a
              # trailing empty entry, which glibc reads as the working directory, so seed
              # every rpath-less bundled ELF with $ORIGIN; the hook then yields
              # "/run/opengl-driver/lib:$ORIGIN".
              while IFS= read -r -d "" file; do
                if [ "$(od -An -tx1 -N4 "$file" | tr -d '[:space:]')" = "7f454c46" ] \
                  && [ -z "$(patchelf --print-rpath "$file")" ]; then
                  patchelf --set-rpath '$ORIGIN' "$file"
                fi
              done < <(find $out/libexec/subsmith -type f -print0)
              # The CLI calls ffmpeg and ffprobe by name; the archive ships its own
              # decode-only ffmpeg, and this PATH directory holds only those two.
              ln -s ../_internal/ffmpeg $out/libexec/subsmith/bin/ffmpeg
              ln -s ../_internal/ffprobe $out/libexec/subsmith/bin/ffprobe
              runHook postInstall
            '';
            postFixup = ''
              makeWrapper $out/libexec/subsmith/subsmith-cli $out/bin/subsmith-cli \
                --prefix PATH : $out/libexec/subsmith/bin
            '';
          };
        in
        {
          default = subsmith;
          subsmith = subsmith;
        };

      devShellFor =
        pkgs:
        let
          pythonSet = (pythonSetFor pkgs).overrideScope (
            workspace.mkEditablePyprojectOverlay { root = "$REPO_ROOT"; }
          );
          virtualenv = pythonSet.mkVirtualEnv "subsmith-dev-env" workspace.deps.all;
        in
        pkgs.mkShell {
          packages = [
            virtualenv
            pkgs.uv
            pkgs.gnumake
            pkgs.ffmpeg
            pkgs.espeak-ng
            pkgs.git
            pkgs.libGL
            pkgs.libxkbcommon
            pkgs.libglvnd
          ];
          env = {
            UV_NO_SYNC = "1";
            UV_PYTHON = pythonSet.python.interpreter;
            UV_PYTHON_DOWNLOADS = "never";
          };
          shellHook = ''
            unset PYTHONPATH
            export REPO_ROOT=$(git rev-parse --show-toplevel 2>/dev/null || pwd)
            if [ -z "''${DISPLAY:-}" ] && [ -z "''${WAYLAND_DISPLAY:-}" ]; then
              export QT_QPA_PLATFORM=offscreen
            fi
          '';
        };
    in
    {
      packages = forAllSystems packageFor;

      devShells = forAllSystems (pkgs: { default = devShellFor pkgs; });

      nixosModules.default = { config, lib, pkgs, ... }:
        let
          system = pkgs.stdenv.hostPlatform.system;
        in
        {
          options.programs.subsmith = {
            enable = lib.mkEnableOption "subsmith, a command line tool that turns a video into timed, translated subtitles";
            package = lib.mkOption {
              type = lib.types.package;
              default = self.packages.${system}.default;
              defaultText = lib.literalExpression "subsmith.packages.${system}.default";
              description = "The subsmith package to install.";
            };
          };

          config = lib.mkIf config.programs.subsmith.enable {
            environment.systemPackages = [ config.programs.subsmith.package ];
          };
        };
    };
}
