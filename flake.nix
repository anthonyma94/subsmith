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
          subsmith = python.pkgs.buildPythonApplication {
            pname = "subsmith";
            version = "0.0.0";
            pyproject = true;
            src = ./.;

            build-system = [ python.pkgs.hatchling ];

            dependencies = with python.pkgs; [
              faster-whisper
              av
              numpy
              onnxruntime
              openai
              pydantic
              pydantic-settings
              platformdirs
              tomlkit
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
    in
    {
      packages = forAllSystems packageFor;
    };
}
