import pytest
import torch

from stickerpatch.model import ConvBlock, UNet


def test_conv_block_changes_channels_and_keeps_spatial_size():
    block = ConvBlock(in_channels=2, out_channels=8)

    output = block(torch.randn(3, 2, 16, 24))

    assert output.shape == (3, 8, 16, 24)


def test_conv_block_output_is_never_negative_after_relu():
    block = ConvBlock(in_channels=1, out_channels=4)

    output = block(torch.randn(2, 1, 8, 8))

    assert (output >= 0).all()


@pytest.mark.parametrize("in_channels", [1, 2])
def test_unet_outputs_one_score_map_per_class_at_input_size(in_channels):
    model = UNet(in_channels=in_channels, num_classes=4, base_channels=8)

    logits = model(torch.randn(2, in_channels, 32, 48))

    assert logits.shape == (2, 4, 32, 48)


def test_unet_handles_the_real_model_input_size():
    model = UNet(in_channels=2, num_classes=4, base_channels=8)

    logits = model(torch.randn(1, 2, 288, 384))

    assert logits.shape == (1, 4, 288, 384)


def test_gradients_reach_the_first_layer_through_the_skip_connections():
    model = UNet(in_channels=1, num_classes=4, base_channels=8)

    model(torch.randn(2, 1, 32, 48)).sum().backward()

    first_weights = model.encoder_blocks[0].layers[0].weight
    assert first_weights.grad is not None
    assert first_weights.grad.abs().sum() > 0


def test_default_width_has_roughly_eight_million_parameters():
    model = UNet(in_channels=1, num_classes=4)

    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    assert 7_000_000 < parameter_count < 8_500_000
