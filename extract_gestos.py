import argparse
import csv
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def parse_time_to_seconds(time_text: str) -> float:
    """
    Converte textos como '75', '75.2', '01:15', '01:15.2', '00:01:15.250' em segundos (float).
    """
    time_text = time_text.strip()
    if not time_text:
        raise ValueError("Tempo vazio.")

    if ":" not in time_text:
        return float(time_text)

    parts = time_text.split(":")
    parts = [p.strip() for p in parts]
    if len(parts) == 2:
        minutes = int(parts[0])
        seconds = float(parts[1])
        return minutes * 60.0 + seconds
    if len(parts) == 3:
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = float(parts[2])
        return hours * 3600.0 + minutes * 60.0 + seconds
    raise ValueError(f"Formato de tempo inválido: {time_text}")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def human_time_from_frame(frame_index: int, fps: float) -> str:
    t = frame_index / fps if fps > 0 else 0.0
    hours = int(t // 3600)
    minutes = int((t % 3600) // 60)
    seconds = int(t % 60)
    millis = int((t - int(t)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"


def save_frame_jpg(
    frame_bgr: np.ndarray,
    output_base: Path,
    class_name: str,
    video_stem: str,
    frame_index: int,
    fps: float,
    quality: int = 95,
) -> Path:
    class_dir = output_base / class_name
    ensure_dir(class_dir)
    ts = human_time_from_frame(frame_index, fps)
    filename = f"{video_stem}_{class_name}_{frame_index:07d}_{ts.replace(':', '-')}.jpg"
    target_path = class_dir / filename
    cv2.imwrite(str(target_path), frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return target_path


def try_build_hand_detector(min_detection_confidence: float, min_tracking_confidence: float):
    try:
        import mediapipe as mp
    except Exception:
        return None, None
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )
    return hands, mp_hands


def hand_present_bgr(frame_bgr: np.ndarray, hands_detector) -> bool:
    if hands_detector is None:
        return True
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    results = hands_detector.process(frame_rgb)
    return results.multi_hand_landmarks is not None and len(results.multi_hand_landmarks) > 0


def build_keymap_for_classes(class_names: List[str]) -> Dict[int, str]:
    """
    Mapeia teclas para classes. Usa '1'..'9','0' e depois 'a'..'z' conforme necessário.
    Retorna dict de key_code (ord) -> class_name.
    """
    key_order: List[str] = list("1234567890") + [chr(c) for c in range(ord("a"), ord("z") + 1)]
    mapping: Dict[int, str] = {}
    for idx, class_name in enumerate(class_names):
        if idx >= len(key_order):
            break
        mapping[ord(key_order[idx])] = class_name
    return mapping


def draw_overlay(
    frame_bgr: np.ndarray,
    overlay_lines: List[str],
    progress: Optional[float] = None,
    selected_class: Optional[str] = None,
) -> np.ndarray:
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    if progress is not None:
        bar_w = int(w * 0.6)
        bar_h = 10
        x0 = int((w - bar_w) / 2)
        y0 = 20
        cv2.rectangle(out, (x0, y0), (x0 + bar_w, y0 + bar_h), (200, 200, 200), 1)
        fill_w = int(bar_w * max(0.0, min(1.0, progress)))
        cv2.rectangle(out, (x0, y0), (x0 + fill_w, y0 + bar_h), (50, 180, 50), -1)

    y = 50
    for line in overlay_lines:
        cv2.putText(out, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 220, 20), 2, cv2.LINE_AA)
        y += 24

    if selected_class:
        label = f"Classe ativa: {selected_class}"
        size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.rectangle(out, (10, h - 20 - size[1] - 10), (20 + size[0] + 10, h - 20), (0, 0, 0), -1)
        cv2.putText(
            out,
            label,
            (15, h - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return out


def manual_mode(
    video_path: Path,
    output_dir: Path,
    class_names: List[str],
    burst_count: int,
    burst_step: int,
    enable_hand_filter: bool,
    min_hand_score: float,
    resize_width: Optional[int],
) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir o vídeo: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    video_stem = video_path.stem

    hands_detector = None
    if enable_hand_filter:
        hands_detector, _ = try_build_hand_detector(min_detection_confidence=min_hand_score, min_tracking_confidence=0.5)
        if hands_detector is None:
            print("Aviso: mediapipe não disponível. Continuação sem filtro de mãos.")

    keymap = build_keymap_for_classes(class_names)
    selected_class = class_names[0] if class_names else "default"
    saved_count: Dict[str, int] = {c: 0 for c in class_names}

    paused = False
    current_frame_index = 0
    burst_remaining = 0

    print("Controles:")
    print(" - Números/letras mapeadas -> seleciona classe")
    print(" - s -> salvar frame na classe ativa")
    print(f" - b -> salvar rajada ({burst_count} frames, passo {burst_step})")
    print(" - Espaço -> pausar/retomar")
    print(" - Setas ←/→ -> andar 1 frame (quando pausado)")
    print(" - q ou ESC -> sair")

    while True:
        if not paused or burst_remaining > 0:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            current_frame_index = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        else:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            current_frame_index = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, current_frame_index - 1))
            current_frame_index = max(0, current_frame_index - 1)

        if resize_width and frame_bgr is not None:
            h, w = frame_bgr.shape[:2]
            if w != 0:
                new_h = int(h * (resize_width / w))
                frame_bgr = cv2.resize(frame_bgr, (resize_width, new_h), interpolation=cv2.INTER_AREA)

        progress = (current_frame_index / total_frames) if total_frames > 0 else None
        overlay = [
            f"Vídeo: {video_stem} ({current_frame_index}/{total_frames}) @ {fps:.2f} fps",
            "s=salvar  b=rajada  espaço=pausa  \u2190/\u2192=passo  q= sair",
        ]
        frame_show = draw_overlay(frame_bgr, overlay, progress=progress, selected_class=selected_class)
        cv2.imshow("Extractor - Manual", frame_show)

        wait_key = cv2.waitKey(1 if not paused else 0) & 0xFFFFFFFF
        key = wait_key & 0xFF

        if key in (ord("q"), 27):
            break

        if key == ord(" "):
            paused = not paused
            continue

        if key == ord("s"):
            if not enable_hand_filter or hand_present_bgr(frame_bgr, hands_detector):
                out_path = save_frame_jpg(
                    frame_bgr, output_dir, selected_class, video_stem, current_frame_index, fps
                )
                saved_count[selected_class] = saved_count.get(selected_class, 0) + 1
                print(f"Salvo: {out_path}")
            else:
                print("Ignorado (sem mãos detectadas).")
            continue

        if key == ord("b"):
            burst_remaining = burst_count
            if burst_remaining <= 0:
                burst_remaining = 0
            continue

        if wait_key in (81, 2424832):  # left
            if paused:
                new_idx = max(0, current_frame_index - 2)
                cap.set(cv2.CAP_PROP_POS_FRAMES, new_idx)
            continue

        if wait_key in (83, 2555904):  # right
            if paused:
                new_idx = min(total_frames - 1, current_frame_index + 1)
                cap.set(cv2.CAP_PROP_POS_FRAMES, new_idx)
            continue

        if key in keymap:
            selected_class = keymap[key]
            print(f"Classe ativa -> {selected_class}")
            continue

        if burst_remaining > 0 and (current_frame_index % max(1, burst_step) == 0):
            if not enable_hand_filter or hand_present_bgr(frame_bgr, hands_detector):
                out_path = save_frame_jpg(
                    frame_bgr, output_dir, selected_class, video_stem, current_frame_index, fps
                )
                saved_count[selected_class] = saved_count.get(selected_class, 0) + 1
                print(f"Rajada salvo: {out_path}")
            else:
                print("Rajada ignorou este frame (sem mãos).")
            burst_remaining -= 1

    cap.release()
    cv2.destroyAllWindows()
    print("Finalizado. Totais por classe:")
    for c in class_names:
        print(f" - {c}: {saved_count.get(c, 0)}")


def load_segments_csv(csv_path: Path) -> List[Tuple[str, float, float]]:
    """
    CSV esperado:
      class,start,end
      thumbs_up,00:01.0,00:03.5
    """
    items: List[Tuple[str, float, float]] = []
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not {"class", "start", "end"}.issubset({h.strip().lower() for h in reader.fieldnames or []}):
            f.seek(0)
            f_reader = csv.reader(f)
            for row in f_reader:
                if not row or len(row) < 3:
                    continue
                class_name = row[0].strip()
                start_s = parse_time_to_seconds(row[1].strip())
                end_s = parse_time_to_seconds(row[2].strip())
                items.append((class_name, start_s, end_s))
            return items
        for row in reader:
            class_name = (row.get("class") or "").strip()
            start_s = parse_time_to_seconds((row.get("start") or "").strip())
            end_s = parse_time_to_seconds((row.get("end") or "").strip())
            items.append((class_name, start_s, end_s))
    return items


def segments_mode(
    video_path: Path,
    output_dir: Path,
    segments_csv: Path,
    fps_out: float,
    enable_hand_filter: bool,
    min_hand_score: float,
    resize_width: Optional[int],
) -> None:
    segments = load_segments_csv(segments_csv)
    if not segments:
        raise RuntimeError("Nenhum segmento válido encontrado no CSV.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir o vídeo: {video_path}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    video_stem = video_path.stem

    hands_detector = None
    if enable_hand_filter:
        hands_detector, _ = try_build_hand_detector(min_detection_confidence=min_hand_score, min_tracking_confidence=0.5)
        if hands_detector is None:
            print("Aviso: mediapipe não disponível. Continuação sem filtro de mãos.")

    step_frames = max(1, int(round(fps_in / max(0.1, fps_out))))
    total_to_process = len(segments)
    processed = 0

    for class_name, start_s, end_s in segments:
        processed += 1
        start_frame = max(0, int(round(start_s * fps_in)))
        end_frame = min(total_frames - 1, int(round(end_s * fps_in)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        frame_index = start_frame

        print(f"[{processed}/{total_to_process}] {class_name}: {start_s:.2f}s -> {end_s:.2f}s")

        while frame_index <= end_frame:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            frame_index = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

            if (frame_index - start_frame) % step_frames != 0:
                continue

            if resize_width and frame_bgr is not None:
                h, w = frame_bgr.shape[:2]
                if w != 0:
                    new_h = int(h * (resize_width / w))
                    frame_bgr = cv2.resize(frame_bgr, (resize_width, new_h), interpolation=cv2.INTER_AREA)

            if enable_hand_filter and not hand_present_bgr(frame_bgr, hands_detector):
                continue

            out_path = save_frame_jpg(frame_bgr, output_dir, class_name, video_stem, frame_index, fps_in)
            print(f"  -> {out_path.name}")

    cap.release()
    print("Extração por segmentos finalizada.")


def auto_mode(
    video_path: Path,
    output_dir: Path,
    class_name: str,
    fps_out: float,
    enable_hand_filter: bool,
    min_hand_score: float,
    resize_width: Optional[int],
) -> None:
    """
    Extrai frames automaticamente ao longo de todo o vídeo para uma única classe.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir o vídeo: {video_path}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    video_stem = video_path.stem

    hands_detector = None
    if enable_hand_filter:
        hands_detector, _ = try_build_hand_detector(min_detection_confidence=min_hand_score, min_tracking_confidence=0.5)
        if hands_detector is None:
            print("Aviso: mediapipe não disponível. Continuação sem filtro de mãos.")

    step_frames = max(1, int(round(fps_in / max(0.1, fps_out))))
    start_frame = 0

    print(f"Iniciando modo automático: {class_name} | alvo ~{fps_out:.2f} fps | step={step_frames}")

    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break
        frame_index = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

        if (frame_index - start_frame) % step_frames != 0:
            continue

        if resize_width and frame_bgr is not None:
            h, w = frame_bgr.shape[:2]
            if w != 0:
                new_h = int(h * (resize_width / w))
                frame_bgr = cv2.resize(frame_bgr, (resize_width, new_h), interpolation=cv2.INTER_AREA)

        if enable_hand_filter and not hand_present_bgr(frame_bgr, hands_detector):
            continue

        out_path = save_frame_jpg(frame_bgr, output_dir, class_name, video_stem, frame_index, fps_in)
        print(f" -> {out_path.name}")

    cap.release()
    print("Extração automática finalizada.")


def main():
    parser = argparse.ArgumentParser(
        description="Extrai frames de gestos a partir de um vídeo para montar um dataset."
    )
    parser.add_argument("--video", type=str, default="D:\projetos\projeto_de_tinyml\videos\video1.mp4", help="Caminho do arquivo de vídeo.")
    parser.add_argument("--outdir", type=str, default="dataset", help="Diretório de saída para as imagens.")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["manual", "segments", "auto"],
        default="manual",
        help="Modo de operação: manual (interativo), segments (CSV) ou auto (amostragem uniforme).",
    )
    parser.add_argument(
        "--classes",
        type=str,
        default="thumbs_up,thumbs_down,palm,fist,ok,peace",
        help="Lista de classes separadas por vírgula (usado no modo manual).",
    )
    parser.add_argument(
        "--class-name",
        type=str,
        default="Others",
        help="Nome da classe única usada no modo auto (padrão: Others).",
    )
    parser.add_argument("--burst-count", type=int, default=5, help="Qtd. de frames em cada rajada (manual).")
    parser.add_argument("--burst-step", type=int, default=2, help="Passo (em frames) entre capturas da rajada (manual).")
    parser.add_argument("--segments", type=str, default="", help="CSV com colunas class,start,end (modo segments).")
    parser.add_argument("--fps-out", type=float, default=4.0, help="FPS de saída (modo auto e segments).")
    parser.add_argument(
        "--detect-hands",
        action="store_true",
        help="Ativa filtro por detecção de mãos (requer mediapipe).",
    )
    parser.add_argument(
        "--min-hand-score",
        type=float,
        default=0.5,
        help="Confiança mínima p/ detecção de mãos (quando --detect-hands).",
    )
    parser.add_argument(
        "--resize-width",
        type=int,
        default=0,
        help="Redimensiona frames para essa largura mantendo proporção (0 = sem redimensionar).",
    )

    args = parser.parse_args()
    video_path = Path(args.video)
    output_dir = Path(args.outdir)
    ensure_dir(output_dir)

    resize_width = args.resize_width if args.resize_width and args.resize_width > 0 else None

    if args.mode == "manual":
        classes = [c.strip() for c in args.classes.split(",") if c.strip()]
        if not classes:
            classes = ["default"]
        manual_mode(
            video_path=video_path,
            output_dir=output_dir,
            class_names=classes,
            burst_count=max(0, args.burst_count),
            burst_step=max(1, args.burst_step),
            enable_hand_filter=bool(args.detect_hands),
            min_hand_score=float(args.min_hand_score),
            resize_width=resize_width,
        )
    elif args.mode == "segments":
        if not args.segments:
            raise RuntimeError("Modo 'segments' requer --segments <arquivo.csv>.")
        segments_csv = Path(args.segments)
        if not segments_csv.exists():
            raise FileNotFoundError(f"Arquivo CSV não encontrado: {segments_csv}")
        segments_mode(
            video_path=video_path,
            output_dir=output_dir,
            segments_csv=segments_csv,
            fps_out=max(0.1, float(args.fps_out)),
            enable_hand_filter=bool(args.detect_hands),
            min_hand_score=float(args.min_hand_score),
            resize_width=resize_width,
        )
    else:
        auto_mode(
            video_path=video_path,
            output_dir=output_dir,
            class_name=str(args.class_name or "Others"),
            fps_out=max(0.1, float(args.fps_out)),
            enable_hand_filter=bool(args.detect_hands),
            min_hand_score=float(args.min_hand_score),
            resize_width=resize_width,
        )


if __name__ == "__main__":
    main()


