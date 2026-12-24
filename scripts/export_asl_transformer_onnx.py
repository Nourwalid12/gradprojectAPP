import json
import csv
from pathlib import Path
import torch
from torch import nn

source = Path(r'C:\Users\nourw\asl-to-arabic\asl\models\transformer\asl_transformer_holdout.pt')
out_dir = Path(__file__).resolve().parents[1] / 'public' / 'models'
out_dir.mkdir(parents=True, exist_ok=True)
checkpoint = torch.load(source, map_location='cpu', weights_only=False)
steps, n_in = int(checkpoint['time_steps']), int(checkpoint['n_in'])
labels = [str(x) for x in checkpoint['labels']]
allowed_labels = ['stop', 'enough', 'ok', 'hello', 'no', 'help', 'medicine', 'sorry', 'hospital', 'where', 'need', 'hungry', 'i', 'me']
if not set(allowed_labels).issubset(labels):
    raise ValueError('Checkpoint is missing one or more app word labels from config.ROUND2_SIGNS')
arch = checkpoint['arch']

class LandmarkTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        d, heads, layers, ff = (int(arch[k]) for k in ('d', 'heads', 'layers', 'ff'))
        self.emb = nn.Sequential(nn.Linear(n_in, d), nn.GELU(), nn.Dropout(0.2), nn.Linear(d, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, steps + 1, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, ff, 0.2, activation='gelu', batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(d, len(labels)))
    def forward(self, x):
        h = self.emb(x)
        h = torch.cat([self.cls.expand(x.shape[0], -1, -1), h], 1) + self.pos[:, :h.shape[1] + 1]
        h = self.enc(h)
        return self.head(self.norm(h[:, 0]))

model = LandmarkTransformer()
model.load_state_dict(checkpoint['state_dict'])
model.eval()
onnx_path = out_dir / 'asl-transformer.onnx'
torch.onnx.export(model, torch.zeros(1, steps, n_in), onnx_path, input_names=['landmarks'], output_names=['logits'], opset_version=17, dynamo=False)
metadata = {'labels': labels, 'allowedLabels': allowed_labels, 'confidenceThreshold': 0.5, 'mean': [float(x) for x in checkpoint['mean']], 'std': [float(x) for x in checkpoint['std']], 'timeSteps': steps, 'featuresPerStep': n_in, 'source': source.name}
with (source.parent.parent.parent / 'asl_vocab.csv').open(encoding='utf-8-sig', newline='') as f:
    metadata['vocabulary'] = {row['gloss']: {'english': row.get('english') or row['gloss'], 'arabic': (row.get('arabic') or '').split('/')[0].strip()} for row in csv.DictReader(f)}
(out_dir / 'asl-transformer-metadata.json').write_text(json.dumps(metadata, ensure_ascii=False), encoding='utf-8')
import onnx
onnx.checker.check_model(onnx.load(onnx_path))
print(f'Exported and validated {onnx_path} ({onnx_path.stat().st_size:,} bytes), {steps}x{n_in}, {len(labels)} labels')
