"""Study-level ConvNeXt with ten learnable label queries.

The small cross-attention head is independently implemented after C-Tran
(CVPR 2021); it is not a copy of the original COCO/VOC implementation.
"""
import torch
from torch import nn
from torchvision.models import convnext_tiny
from torchvision.transforms import ColorJitter, Compose, Normalize, Resize, ToTensor
from utils import CLASS_NUM, read_image


class StudyModel(nn.Module):
    def __init__(self, hidden=256, dropout=0.1):
        super().__init__()
        backbone = convnext_tiny(weights=None)
        self.features = backbone.features
        self.base_norm = nn.LayerNorm(768, eps=1e-6)
        self.base_head = nn.Linear(768, CLASS_NUM)
        self.project = nn.Conv2d(768, hidden, 1)
        self.queries = nn.Parameter(torch.empty(CLASS_NUM, hidden))
        nn.init.normal_(self.queries, std=0.02)
        self.attention = nn.MultiheadAttention(hidden, 4, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden)
        self.class_weight = nn.Parameter(torch.empty(CLASS_NUM, hidden))
        self.class_bias = nn.Parameter(torch.zeros(CLASS_NUM))
        nn.init.normal_(self.class_weight, std=0.02)

    def forward(self, images):
        mean = images.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
        std = images.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
        maps = self.features((images * 0.5 + 0.5 - mean) / std)
        baseline = self.base_head(self.base_norm(maps.mean(dim=(2, 3))))
        feature = self.project(maps)
        tokens = feature.flatten(2).transpose(1, 2)
        query = self.queries.unsqueeze(0).expand(len(images), -1, -1)
        attended, _ = self.attention(query, tokens, tokens, need_weights=False)
        attended = self.norm(attended + query)
        return baseline + 0.1 * ((attended * self.class_weight).sum(-1) + self.class_bias)

    def initialize_from_cxr(self, path):
        source = torch.load(path, map_location='cpu', weights_only=True)
        if source.get('architecture') != 'convnext_tiny':
            raise ValueError('Source checkpoint must be ConvNeXt-Tiny.')
        weights = {key[len('backbone.features.'):]: value for key, value in source['state_dict'].items()
                   if key.startswith('backbone.features.')}
        self.features.load_state_dict(weights, strict=True)
        self.base_norm.weight.data.copy_(source['state_dict']['backbone.classifier.0.weight'])
        self.base_norm.bias.data.copy_(source['state_dict']['backbone.classifier.0.bias'])
        self.base_head.weight.data.copy_(source['state_dict']['backbone.classifier.2.1.weight'])
        self.base_head.bias.data.copy_(source['state_dict']['backbone.classifier.2.1.bias'])


def transform(image_size=320, augment=False):
    steps = [Resize((image_size, image_size))]
    if augment:
        steps.append(ColorJitter(brightness=0.08, contrast=0.08))
    steps.extend([ToTensor(), Normalize([0.5] * 3, [0.5] * 3)])
    return Compose(steps)


class StudyDataset(torch.utils.data.Dataset):
    def __init__(self, records, image_size=320, train=False, max_train_views=2):
        self.groups = {}
        for record in records:
            key = (record['subject_id'], record['study_id'])
            self.groups.setdefault(key, []).append(record)
        self.keys = list(self.groups)
        self.train = train
        self.max_train_views = max_train_views
        self.transform = transform(image_size, augment=train)
        if not self.keys:
            raise ValueError('No studies found.')

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        key = self.keys[index]
        records = self.groups[key]
        if self.train and len(records) > self.max_train_views:
            selected = torch.randperm(len(records))[:self.max_train_views].tolist()
            records = [records[i] for i in selected]
        images = torch.stack([self.transform(read_image(r['image_path'])) for r in records])
        label = records[0].get('labels')
        target = None if label is None else torch.as_tensor(label, dtype=torch.float32)
        return images, target, key[0], key[1]


def collate_studies(items):
    images, targets, owners, studies, indices = [], [], [], [], []
    for position, (x, y, owner, study) in enumerate(items):
        images.append(x)
        if y is not None:
            targets.append(y)
        owners.append(owner)
        studies.append(study)
        indices.extend([position] * len(x))
    return (torch.cat(images), None if not targets else torch.stack(targets),
            owners, studies, torch.tensor(indices, dtype=torch.long))


def pool_logits(image_logits, study_index, study_count):
    sums = torch.zeros(study_count, CLASS_NUM, device=image_logits.device, dtype=image_logits.dtype)
    sums.index_add_(0, study_index, image_logits)
    counts = torch.bincount(study_index, minlength=study_count).clamp_min(1)
    return sums / counts[:, None]
