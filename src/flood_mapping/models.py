"""MSCA-EviNet feature extractor, attention backbone, and model assembly."""

from .common import (
    ATTENTION_SIZE, BACKBONE_SCHEMA, DEVICE, HAND_INPUT_REPRESENTATION,
    MODEL_SIZE, torch, nn, F,
)


class MultiScaleBlock(nn.Module):
    """Efficient residual convolution with three receptive fields (3, 5, 7)."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.branches = nn.ModuleList(
            nn.Conv2d(out_channels, out_channels, 3, padding=d, dilation=d,
                      groups=out_channels, bias=False)
            for d in (1, 2, 3)
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(3 * out_channels, out_channels, 1, bias=False),
            nn.GroupNorm(8, out_channels),
        )
        self.norm = nn.GroupNorm(8, out_channels)

    def forward(self, x):
        residual = self.project(x)
        x = F.gelu(self.norm(residual))
        multiscale = self.fuse(torch.cat([branch(x) for branch in self.branches], dim=1))
        return F.gelu(residual + multiscale)


class MSMCFEEncoder(nn.Module):
    """MSMCFE encoder with five locally implemented multi-scale feature levels."""

    def __init__(self, input_channels=4):
        super().__init__()
        widths = (32, 64, 128, 256, 256)
        self.inc = MultiScaleBlock(input_channels, widths[0])
        self.down = nn.ModuleList(
            nn.Sequential(nn.MaxPool2d(2), MultiScaleBlock(a, b))
            for a, b in zip(widths, widths[1:])
        )

    def forward(self, image):
        features = [self.inc(image)]
        for block in self.down:
            features.append(block(features[-1]))
        return features


class SpatialChannelAttention(nn.Module):
    """Spatial self-attention followed by cross-channel attention.

    Spatial attention operates on the bounded attention grid, while channel
    attention compares feature channels within each head rather than pixels.
    """

    def __init__(self, channels=128, heads=4):
        super().__init__()
        if channels % heads:
            raise ValueError("Attention channels must be divisible by heads.")
        self.heads = heads
        self.head_dim = channels // heads
        self.spatial_norm = nn.GroupNorm(8, channels)
        self.spatial_qkv = nn.Conv2d(channels, 3 * channels, 1, bias=False)
        self.spatial_out = nn.Conv2d(channels, channels, 1, bias=False)
        self.channel_norm = nn.GroupNorm(8, channels)
        self.channel_qkv = nn.Conv2d(channels, 3 * channels, 1, bias=False)
        self.channel_out = nn.Conv2d(channels, channels, 1, bias=False)
        self.log_temperature = nn.Parameter(torch.zeros(heads, 1, 1))

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.spatial_qkv(self.spatial_norm(x)).chunk(3, dim=1)
        q, k, v = [t.reshape(b, self.heads, self.head_dim, h*w).transpose(-1, -2).contiguous()
                   for t in (q, k, v)]
        spatial = F.scaled_dot_product_attention(q, k, v)
        spatial = spatial.transpose(-1, -2).reshape(b, c, h, w)
        x = x + self.spatial_out(spatial)

        q, k, v = self.channel_qkv(self.channel_norm(x)).chunk(3, dim=1)
        q, k, v = [t.reshape(b, self.heads, self.head_dim, h*w) for t in (q, k, v)]
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        weights = ((q @ k.transpose(-1, -2)) *
                   self.log_temperature.clamp(-4, 4).exp()).softmax(dim=-1)
        channel = (weights @ v).reshape(b, c, h, w)
        return x + self.channel_out(channel)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.reduce = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.fuse = MultiScaleBlock(out_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = self.reduce(x)
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([x, skip], dim=1))


class LWDDecoder(nn.Module):
    """Lightweight skip-connected decoder returning 32 full-grid channels."""

    def __init__(self):
        super().__init__()
        self.up = nn.ModuleList([
            DecoderBlock(256, 256, 128),
            DecoderBlock(128, 128, 64),
            DecoderBlock(64, 64, 32),
            DecoderBlock(32, 32, 32),
        ])

    def forward(self, bottleneck, features):
        x = bottleneck
        for block, skip in zip(self.up, reversed(features[:-1])):
            x = block(x, skip)
        return x


class MSCAEviNet(nn.Module):
    """Local MSMCFE encoder / spatial and cross-channel attention / decoder backbone; four constrained residual features.

    Z1/Z2: normalized SAR input + learned CNN residual.
    Z3: sigmoid(logit(JRC) + bounded learned residual), strictly in (0,1).
    Z4: nonnegative HAND in ORIGINAL METRES + bounded CNN residual.
    Phase-1 head sees normalized Z4; phase-2 rule graph receives actual Z4 metres.
    """
    def __init__(self, channel_indices, mean, std, hand_input_mean, hand_input_std):
        super().__init__()
        if tuple(channel_indices) != (0, 1, 2, 3):
            raise ValueError('Expected VV/VH/JRC/HAND in this exact order.')
        self.channel_indices = tuple(channel_indices)
        self.input_channels = 4
        self.register_buffer('mean', mean.view(1, 4, 1, 1).clone())
        self.register_buffer('std', std.view(1, 4, 1, 1).clone())
        self.register_buffer('hand_input_mean', hand_input_mean.reshape(1, 1, 1, 1).clone())
        self.register_buffer('hand_input_std', hand_input_std.reshape(1, 1, 1, 1).clone())
        self.encoder = MSMCFEEncoder(4)
        self.decoder = LWDDecoder()
        self.to_attention = nn.Conv2d(256, 128, 1, bias=False)
        self.attention = SpatialChannelAttention(128, heads=4)
        self.from_attention = nn.Conv2d(128, 256, 1, bias=False)
        for layer in (self.encoder, self.decoder, self.to_attention, self.attention, self.from_attention):
            layer.apply(self.initialize_weights)
        nn.init.zeros_(self.from_attention.weight)
        self.to_four = nn.Conv2d(32, 4, 1, bias=True)
        nn.init.zeros_(self.to_four.weight)
        nn.init.zeros_(self.to_four.bias)
        self.segmentation_head = nn.Conv2d(4, 3, 1)

    @staticmethod
    def initialize_weights(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
            if m.weight is not None:
                nn.init.ones_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def prepare_input(self, image):
        if image.ndim != 4 or image.shape[1] != 4:
            raise ValueError('Expected [B,4,H,W] inputs.')
        normalized = (image.float() - self.mean) / self.std
        normalized[:, 3:4] = (image[:, 3:4].float() - self.hand_input_mean) / self.hand_input_std
        channels = []
        for i in range(4):
            channels.append(F.interpolate(
                normalized[:, i:i+1], size=MODEL_SIZE,
                mode='nearest' if i == 2 else 'bilinear',
                **({} if i == 2 else {'align_corners': False})))
        return torch.cat(channels, 1)

    def extract_features(self, image):
        image = image.float()
        original_size = image.shape[-2:]
        x = self.prepare_input(image)
        skips = self.encoder(x)
        deepest = skips[-1]
        attention_features = F.interpolate(self.to_attention(deepest), size=ATTENTION_SIZE,
                                      mode='bilinear', align_corners=False)
        attention_features = self.attention(attention_features)
        attention_features = F.interpolate(attention_features, size=deepest.shape[-2:],
                                      mode='bilinear', align_corners=False)
        bottleneck = deepest + self.from_attention(attention_features)
        decoded = self.decoder(bottleneck, skips)
        if decoded.shape[1] != self.to_four.in_channels:
            raise RuntimeError(f'Expected 32 decoder channels, got {decoded.shape[1]}.')
        residual = self.to_four(decoded)
        if residual.shape[-2:] != original_size:
            residual = F.interpolate(residual, size=original_size,
                                     mode='bilinear', align_corners=False)

        sar = (image[:, :2] - self.mean[:, :2]) / self.std[:, :2]
        z_sar = sar + residual[:, :2]

        jrc = image[:, 2:3].clamp(0.0, 1.0)
        jrc_base_logit = torch.logit(jrc * 0.998 + 0.001)
        z_jrc = torch.sigmoid(jrc_base_logit + 0.25 * torch.tanh(residual[:, 2:3]))

        hand_m = image[:, 3:4].clamp_min(0.0)
        hand_correction = 0.10 * (1.0 + hand_m) * torch.tanh(residual[:, 3:4])
        z_hand_m = F.relu(hand_m + hand_correction)
        return torch.cat([z_sar, z_jrc, z_hand_m], dim=1)

    def forward(self, image):
        four = self.extract_features(image)
        z4_log = torch.log1p(four[:, 3:4])
        z4_norm = (z4_log - self.mean[:, 3:4]) / self.std[:, 3:4]
        head_input = torch.cat([four[:, :3], z4_norm], dim=1)
        return self.segmentation_head(head_input), four

def make_model(task, channels, stats):
    if task != 3:
        raise ValueError('This model is only for three classes.')
    return MSCAEviNet(channels, stats['mean'], stats['std'],
                            stats['hand_input_mean'], stats['hand_input_std']).to(DEVICE)

def load_extractor_weights(cnn, checkpoint, stats):
    if checkpoint.get('backbone_schema') != BACKBONE_SCHEMA:
        raise ValueError('Checkpoint uses a different backbone. Retrain with the local model.')
    if checkpoint.get('hand_input_representation') != HAND_INPUT_REPRESENTATION:
        raise ValueError('Checkpoint uses incompatible HAND inputs. Train with original HAND input; '
                         'old log-input and all-raw-graph runs cannot be resumed here.')
    state = checkpoint.get('cnn', checkpoint.get('model'))
    if state is None:
        raise ValueError('Extractor checkpoint must contain cnn or model weights.')
    for name in ('mean', 'std'):
        actual = state[name].detach().cpu().reshape(-1)
        expected = stats[name].detach().cpu().reshape(-1)
        if not torch.allclose(actual, expected, atol=1e-6, rtol=1e-5):
            raise ValueError(f'Extractor {name} differs from current TRAIN preprocessing statistics.')
    for name in ('hand_input_mean', 'hand_input_std'):
        if not torch.allclose(state[name].detach().cpu().reshape(-1), stats[name].detach().cpu().reshape(-1), atol=1e-6, rtol=1e-5):
            raise ValueError(f'Extractor {name} differs from raw-HAND TRAIN statistics.')
    cnn.load_state_dict(state, strict=True)
