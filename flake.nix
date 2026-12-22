{
  description = "subsmith: turn a video into timed, translated subtitles";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
      packageFor = pkgs:
        let
          python = pkgs.python314;
          # The package literal `__version__` is the one project version; read it from the
          # source file rather than restating it in the derivation.
          projectVersion = builtins.head (
            builtins.match ".*__version__ = \"([^\"]+)\".*"
              (builtins.readFile ./src/subsmith/__init__.py)
          );
          # nixpkgs av is 19, which pyproject forbids because faster-whisper 1.2.1
          # passes metadata_errors, an argument av 19 removed; pin the last compatible release.
          av = python.pkgs.av.overridePythonAttrs (old: {
            version = "18.1.1";
            src = pkgs.fetchurl {
              url = "https://github.com/PyAV-Org/PyAV/archive/refs/tags/v18.1.1.tar.gz";
              hash = "sha256-e325lMRHniQfYA7kPqYk2R9md9k4DfeCRvF6rpqcBoA=";
            };
          });
          # faster-whisper propagates its own av; point it at the pinned release too.
          faster-whisper = python.pkgs.faster-whisper.override { av = av; };
          subsmith = python.pkgs.buildPythonApplication {
            pname = "subsmith";
            version = projectVersion;
            pyproject = true;
            src = ./.;

            build-system = [ python.pkgs.hatchling ];

            dependencies = [
              python.pkgs.pyside6
              faster-whisper
              av
              python.pkgs.numpy
              python.pkgs.onnxruntime
              python.pkgs.openai
              python.pkgs.pydantic
              python.pkgs.pydantic-settings
              python.pkgs.platformdirs
              python.pkgs.tomlkit
              python.pkgs.watchdog
            ];

            nativeBuildInputs = [ pkgs.makeWrapper ];

            postInstall = ''
              wrapProgram $out/bin/subsmith-cli \
                --prefix PATH : ${pkgs.lib.makeBinPath [ pkgs.ffmpeg ]}
            '';

            pythonImportsCheck = [ "subsmith" ];
          };
        in {
          default = subsmith;
          subsmith = subsmith;
        };
      devShellFor = pkgs:
        let
          python = pkgs.python314;
          # Same av pin as the package derivation above.
          av = python.pkgs.av.overridePythonAttrs (old: {
            version = "18.1.1";
            src = pkgs.fetchurl {
              url = "https://github.com/PyAV-Org/PyAV/archive/refs/tags/v18.1.1.tar.gz";
              hash = "sha256-e325lMRHniQfYA7kPqYk2R9md9k4DfeCRvF6rpqcBoA=";
            };
          });
          faster-whisper = python.pkgs.faster-whisper.override { av = av; };
          pythonEnv = python.withPackages (ps: [
            ps.pyside6
            faster-whisper
            av
            ps.numpy
            ps.onnxruntime
            ps.openai
            ps.pydantic
            ps.pydantic-settings
            ps.platformdirs
            ps.tomlkit
            ps.watchdog
            ps.pytest
            ps.pytest-qt
            ps.hatchling
            ps.pyinstaller
          ]);
          # Run the working tree, not the store copy of the package.
          subsmith-cli = pkgs.writeShellScriptBin "subsmith-cli" ''
            exec ${pythonEnv}/bin/python -m subsmith.cli "$@"
          '';
        in pkgs.mkShell {
          packages = [
            pythonEnv
            pkgs.ruff
            pkgs.mypy
            pkgs.gnumake
            pkgs.ffmpeg
            pkgs.espeak-ng
            pkgs.git
            pkgs.libGL
            pkgs.libxkbcommon
            pkgs.libglvnd
            subsmith-cli
          ];
          shellHook = ''
            export PYTHONPATH="$PWD/src''${PYTHONPATH:+:$PYTHONPATH}"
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
