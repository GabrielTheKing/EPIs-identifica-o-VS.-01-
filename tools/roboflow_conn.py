#!/usr/bin/env python
# GuardAI EPI — Copyright (C) 2026 Gabriel Telles e colaboradores
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Conexão com o Roboflow — curadoria do dataset de EPI.

Roda no venv ISOLADO ``venv-roboflow``, nunca no venv de detecção: o SDK do
Roboflow puxa ``opencv-python-headless``, que sobrescreve o ``cv2`` usado pela
captura de câmera. Os dois ambientes não têm motivo para se misturar.

    ./venv-roboflow/bin/python tools/roboflow_conn.py check
    ./venv-roboflow/bin/python tools/roboflow_conn.py upload ./fotos --batch talhao-3
    ./venv-roboflow/bin/python tools/roboflow_conn.py download 1

Credenciais saem do .env na raiz do projeto (ver .env.example).
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="urllib3 v2 only supports OpenSSL")

from dotenv import load_dotenv  # noqa: E402
from roboflow import Roboflow  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _require(name: str) -> str:
    value = (os.getenv(name) or "").strip()
    if not value:
        sys.exit(
            f"{name} não está definida no .env.\n"
            f"Copie o bloco Roboflow de .env.example e preencha."
        )
    return value


def _connect():
    rf = Roboflow(api_key=_require("ROBOFLOW_API_KEY"))
    workspace = rf.workspace(os.getenv("ROBOFLOW_WORKSPACE") or None)
    return rf, workspace


def _project(workspace):
    return workspace.project(_require("ROBOFLOW_PROJECT"))


def cmd_check(_args) -> None:
    """Valida a chave e mostra o que ela enxerga."""
    _, workspace = _connect()
    print(f"workspace : {workspace.name}  ({workspace.url})")

    # workspace.projects() constroi objetos Project, e o SDK (1.2.16) assume que
    # todo projeto traz o campo "annotation" — um projeto criado pela metade no
    # painel nao traz, e a listagem inteira estoura com KeyError. A lista crua em
    # project_list nao tem esse problema.
    projects = workspace.project_list
    print(f"projetos  : {len(projects)}")
    for item in projects:
        slug = (item.get("id") or "").split("/")[-1]
        if not slug:
            print(f"            [incompleto] {item.get('name')} — sem slug, ignore")
            continue
        print(f"            {slug}  ({item.get('name')}, {item.get('images', 0)} imagens)")

    wanted = (os.getenv("ROBOFLOW_PROJECT") or "").strip()
    if not wanted:
        print("\nROBOFLOW_PROJECT não definida — defina-a para usar upload/download.")
        return

    project = workspace.project(wanted)
    versions = project.versions()
    print(f"\nprojeto   : {project.name}  ({project.type})")
    print(f"id        : {project.id}")
    print(f"imagens   : {project.images}  ({project.unannotated} sem anotação)")
    print(f"classes   : {project.classes or 'nenhuma ainda'}")
    print(f"versões   : {[v.version for v in versions] or 'nenhuma gerada ainda'}")


def cmd_upload(args) -> None:
    """Sobe uma pasta de imagens como um batch nomeado."""
    folder = Path(args.folder).expanduser().resolve()
    if not folder.is_dir():
        sys.exit(f"Pasta não encontrada: {folder}")

    images = sorted(
        p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        sys.exit(f"Nenhuma imagem em {folder}")

    _, workspace = _connect()
    project = _project(workspace)

    batch = args.batch or folder.name
    tags = [t.strip() for t in (args.tags or "").split(",") if t.strip()]

    print(f"{len(images)} imagens → {project.name} / batch '{batch}' / split '{args.split}'")
    if tags:
        print(f"tags: {tags}")

    sent, failed = 0, []
    for path in images:
        try:
            project.upload(
                str(path),
                batch_name=batch,
                split=args.split,
                tag_names=tags or None,
                num_retry_uploads=2,
            )
            sent += 1
            print(f"  [{sent}/{len(images)}] {path.name}")
        except Exception as exc:  # noqa: BLE001 — relatar e seguir
            failed.append((path.name, exc))
            print(f"  FALHOU {path.name}: {exc}")

    print(f"\nenviadas: {sent}   falhas: {len(failed)}")
    if failed:
        sys.exit(1)


def cmd_download(args) -> None:
    """Baixa uma versão gerada, pronta para treino local."""
    _, workspace = _connect()
    project = _project(workspace)

    destination = Path(args.out).expanduser().resolve()
    print(f"baixando versão {args.version} em formato '{args.format}' → {destination}")

    dataset = project.version(args.version).download(
        args.format, location=str(destination), overwrite=True
    )
    print(f"\npronto: {dataset.location}")

    data_yaml = Path(dataset.location) / "data.yaml"
    if data_yaml.exists():
        print(f"\n--- {data_yaml} ---")
        print(data_yaml.read_text().strip())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="valida a chave e lista workspace/projetos").set_defaults(
        func=cmd_check
    )

    up = sub.add_parser("upload", help="sobe uma pasta de imagens")
    up.add_argument("folder", help="pasta com as imagens")
    up.add_argument("--batch", help="nome do batch (padrão: nome da pasta)")
    up.add_argument("--split", default="train", choices=["train", "valid", "test"])
    up.add_argument("--tags", help="tags separadas por vírgula, ex: light:sol,dist:longe")
    up.set_defaults(func=cmd_upload)

    down = sub.add_parser("download", help="baixa uma versão gerada")
    down.add_argument("version", type=int, help="número da versão")
    down.add_argument("--format", default="yolov8", help="formato de export (padrão: yolov8)")
    down.add_argument("--out", default=str(BASE_DIR / "datasets" / "epi"), help="pasta destino")
    down.set_defaults(func=cmd_download)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
