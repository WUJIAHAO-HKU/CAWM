"""Export the complete saved RGB sequence; no generated frames or model overlays."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import torch


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episode', type=Path, required=True)
    args = parser.parse_args()
    root = args.episode
    status = json.loads((root / 'status.json').read_text())
    assert status['success'] is True
    paths = sorted(root.glob('public-observation-*.pt'))
    indices = [int(p.stem.rsplit('-', 1)[1]) for p in paths]
    assert indices == list(range(207)), indices
    out = root / 'success-rgb-v183'
    out.mkdir(exist_ok=True)
    destination = out / 'M0_Task2_complete_dual_RGB.mp4'
    writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*'mp4v'), 10, (1024, 630))
    assert writer.isOpened()
    selected = []
    source = []
    for index, path in zip(indices, paths):
        obs = torch.load(path, map_location='cpu', weights_only=True)
        rgb = obs['rgb'][0].permute(0, 2, 3, 1).numpy()
        assert rgb.dtype == np.uint8 and rgb.shape == (2, 512, 512, 3)
        image = np.full((630, 1024, 3), (28, 24, 20), np.uint8)
        image[76:588, :512] = rgb[0, :, :, ::-1]
        image[76:588, 512:] = rgb[1, :, :, ::-1]
        def label(text, xy, size=.53, color=(225, 229, 233)):
            cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)
        label('QAWM-Contact | Complete Task2 closed loop', (16, 24), .67, (161, 217, 190))
        label('FIXED RGB / global workspace', (16, 61))
        label('WRIST RGB / local interaction', (528, 61))
        phase = 'Task actions' if index < 196 else 'Fixed 1 s stability observation'
        label('Simulation %.1f s | step %03d/206 | %s' % (index/10, index, phase), (16, 612), .50)
        label('Recorded RGB | 50 um cube | seed 2026112502', (618, 24), .43)
        writer.write(image)
        source.append({'file': path.name, 'sha256': sha(path)})
        if index in [0, 40, 80, 120, 160, 196, 206]:
            cv2.imwrite(str(out / ('frame-%03d.png' % index)), image)
            selected.append(cv2.resize(image, (512, 315)))
    writer.release()
    cap = cv2.VideoCapture(str(destination))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS)
    decoded = 0
    while cap.read()[0]:
        decoded += 1
    cap.release()
    assert count == decoded == 207 and abs(fps-10)<1e-6
    selected.append(np.zeros_like(selected[0]))
    contact_sheet = np.vstack([np.hstack(selected[i:i+2]) for i in range(0, 8, 2)])
    cv2.imwrite(str(out/'contact-sheet.png'), contact_sheet)
    receipt = dict(schema='qawm-complete-recorded-RGB-success-v183',
        episode=str(root), seed=2026112502, checkpoint_stage='original frozen300, not v182 repair',
        source_plan_sha256=status['plan_sha256'], actual_success=True,
        controls=206, task_controls=196, stability_controls=10, stability_seconds=1,
        source_images=207, encoded_frames=207, fps=10, duration_s=20.7,
        time_basis='Simulation time; does not represent wall-clock inference throughput',
        video_sha256=sha(destination), renderer_sha256=sha(Path(__file__)),
        RGB='Original 512x512 pixels per camera; no contrast enhancement, interpolation, or synthesis',
        internal_model_tensors_recorded=False, source=source)
    (out/'VIDEO_READY.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps({k:v for k,v in receipt.items() if k != 'source'}))


if __name__ == '__main__':
    main()
