import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
TABULAR_DIM=7

def init_weights_bigru(module: nn.Module):
    """Orthogonal init for recurrent weights, Xavier for linear, zero biases."""
    for name, param in module.named_parameters():
        if "weight_ih" in name:
            nn.init.xavier_uniform_(param.data)
        elif "weight_hh" in name:
            nn.init.orthogonal_(param.data)
        elif "bias" in name:
            param.data.fill_(0)
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            module.bias.data.fill_(0)

class ResidualBiGRULayer(nn.Module):
    """Single bidirectional GRU layer wrapped with LayerNorm + residual projection,
    so stacking many layers stays trainable (mitigates vanishing gradients)."""

    def __init__(self, input_size, hidden_size, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True, bidirectional=True)
        out_size = hidden_size * 2
        self.norm = nn.LayerNorm(out_size)
        self.dropout = nn.Dropout(dropout)
        # Project the residual path to match the GRU's output width if needed
        self.residual_proj = (nn.Linear(input_size, out_size)
                               if input_size != out_size else nn.Identity())
        init_weights_bigru(self)

    def forward(self, x, lengths=None):
        if lengths is not None:
            packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            packed_out, h_n = self.gru(packed)
            out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=x.size(1))
        else:
            out, h_n = self.gru(x)
        residual = self.residual_proj(x)
        out = self.norm(out + residual)
        out = self.dropout(out)
        return out, h_n

class StackedBiGRUEncoder(nn.Module):
    """Stacks several ResidualBiGRULayer blocks with an input BatchNorm and supports
    variable-length sequences via packed sequences."""

    def __init__(self, input_channels=12, hidden_size=128, num_layers=3, dropout=0.2):
        super().__init__()
        self.input_bn = nn.BatchNorm1d(input_channels)
        layers = []
        in_size = input_channels
        for i in range(num_layers):
            layers.append(ResidualBiGRULayer(in_size, hidden_size, dropout=dropout))
            in_size = hidden_size * 2
        self.layers = nn.ModuleList(layers)
        self.output_dim = in_size

    def forward(self, x, lengths=None):
        # x: (B, 12, T) -> BatchNorm over channels -> (B, T, 12) for GRU
        x = self.input_bn(x)
        x = x.transpose(1, 2)  # (B, T, C)
        h_n_last = None
        for layer in self.layers:
            x, h_n_last = layer(x, lengths)
        return x, h_n_last

class TemporalAttention(nn.Module):
    """Additive (Bahdanau-style) attention over the GRU's per-timestep outputs.
    Produces a single context vector plus the attention-weight trace for visualization."""

    def __init__(self, hidden_dim, attn_dim=128):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, attn_dim)
        self.score = nn.Linear(attn_dim, 1, bias=False)
        init_weights_bigru(self)

    def forward(self, gru_out, mask=None):
        # gru_out: (B, T, H)
        energy = torch.tanh(self.proj(gru_out))          # (B, T, A)
        scores = self.score(energy).squeeze(-1)          # (B, T)
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        weights = F.softmax(scores, dim=1)                # (B, T)
        context = torch.bmm(weights.unsqueeze(1), gru_out).squeeze(1)  # (B, H)
        return context, weights

class ResidualFCBlock(nn.Module):
    def __init__(self, dim, dropout=0.3):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        init_weights_bigru(self)

    def forward(self, x):
        residual = x
        x = F.gelu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return self.norm(x + residual)

class ClassificationHead(nn.Module):
    def __init__(self, in_dim, hidden_dim=128, dropout=0.3):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.res_block = ResidualFCBlock(hidden_dim, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, 1)
        init_weights_bigru(self)

    def forward(self, x):
        x = F.gelu(self.in_proj(x))
        x = self.res_block(x)
        x = self.dropout(x)
        logit = self.out(x)
        return logit.squeeze(-1)

class BiGRUECGClassifier(nn.Module):
    def __init__(self, input_channels=12, hidden_size=128, num_gru_layers=3,
                 attn_dim=128, fc_hidden=128, dropout=0.3, tabular_dim=TABULAR_DIM):
        super().__init__()
        self.encoder = StackedBiGRUEncoder(input_channels, hidden_size, num_gru_layers, dropout)
        self.attention = TemporalAttention(self.encoder.output_dim, attn_dim)
        # Tier 1 change: classification head now takes ECG hidden features CONCATENATED with
        # the tabular clinical/demographic vector, so the model sees information the raw
        # waveform alone doesn't carry (age, sex, heart rate, intervals).
        self.head = ClassificationHead(self.encoder.output_dim + tabular_dim, fc_hidden, dropout)
        self.feature_dim = self.encoder.output_dim + tabular_dim  # exposed for the fusion notebook to read

    def forward(self, x, tab, lengths=None, mask=None, return_attention=False):
        gru_out, _ = self.encoder(x, lengths)                     # (B, T, H)
        ecg_features, attn_w = self.attention(gru_out, mask)      # (B, H) -- pooled vector, BEFORE concatenation
        fused_features = torch.cat([ecg_features, tab], dim=1)    # (B, H + TABULAR_DIM)
        logit = self.head(fused_features)
        if return_attention:
            return logit, fused_features, attn_w
        return logit, fused_features

def init_weights_resnet(module: nn.Module):
    for m in module.modules():
        if isinstance(m, nn.Conv1d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(m, nn.BatchNorm1d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)

class ResNet34_1D(nn.Module):
    def __init__(self, block=BasicBlock, in_channels=12, tabular_dim=TABULAR_DIM):
        super().__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, 3)
        self.layer2 = self._make_layer(block, 128, 4, stride=2)
        self.layer3 = self._make_layer(block, 256, 6, stride=2)
        self.layer4 = self._make_layer(block, 512, 3, stride=2)

        self.avgpool = nn.AdaptiveAvgPool1d(1)
        # Tier 1 change: fc layer now takes conv features CONCATENATED with the tabular
        # clinical/demographic vector, so the model sees information the raw waveform
        # alone doesn't carry (age, sex, heart rate, intervals).
        self.fc = nn.Linear(512 + tabular_dim, 1)   # single logit for binary classification
        self.feature_dim = 512 + tabular_dim  # exposed for the fusion notebook to read
        init_weights_resnet(self)

    def _make_layer(self, block, out_channels, blocks, stride=1):
        layers = [block(self.in_channels, out_channels, stride)]
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x, tab):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        conv_features = torch.flatten(x, 1)                     # (B, 512) -- pooled vector, BEFORE concatenation
        fused_features = torch.cat([conv_features, tab], dim=1)  # (B, 512 + TABULAR_DIM)
        logit = self.fc(fused_features).squeeze(-1)               # raw logit, shape (B,)
        return logit, fused_features
