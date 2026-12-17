# Style suppression examples

Each row uses the same prompt and initial noise for all three images. The object is Cats. The targeted intervention changes one selected SAE feature. The mismatched control uses the feature, threshold and scale from another style.

[Run the examples and check the classifier](../../../examples/README.md#suppress-a-style) · [Protocol and quantitative results](../../../configs/paper/style_suppression/README.md) · [All examples](../README.md)

## Visible attenuation

| Generator and target style | Baseline | Targeted | Mismatched |
| --- | --- | --- | --- |
| **SANA-Sprint**<br>Mosaic<br>None, TopK | ![Mosaic baseline](01-baseline.jpg) | ![Mosaic targeted](01-targeted.jpg) | ![Mosaic mismatched](01-mismatched.jpg) |
| **SANA-Sprint**<br>Blossom Season<br>None, TopK | ![Blossom Season baseline](02-baseline.jpg) | ![Blossom Season targeted](02-targeted.jpg) | ![Blossom Season mismatched](02-mismatched.jpg) |
| **Nitro-1-PixArt**<br>Pencil Drawing<br>Geo. median, JumpReLU | ![Pencil Drawing baseline](03-baseline.jpg) | ![Pencil Drawing targeted](03-targeted.jpg) | ![Pencil Drawing mismatched](03-mismatched.jpg) |
| **SANA-Sprint**<br>Pencil Drawing<br>Geo. median, L1 | ![Pencil Drawing baseline](04-baseline.jpg) | ![Pencil Drawing targeted](04-targeted.jpg) | ![Pencil Drawing mismatched](04-mismatched.jpg) |
| **SANA-Sprint**<br>Mosaic<br>Mean center, L1 | ![Mosaic baseline](05-baseline.jpg) | ![Mosaic targeted](05-targeted.jpg) | ![Mosaic mismatched](05-mismatched.jpg) |
| **SANA-Sprint**<br>Watercolor<br>RMS, JumpReLU | ![Watercolor baseline](06-baseline.jpg) | ![Watercolor targeted](06-targeted.jpg) | ![Watercolor mismatched](06-mismatched.jpg) |
| **SANA-Sprint**<br>Blossom Season<br>Mean center, L1 | ![Blossom Season baseline](07-baseline.jpg) | ![Blossom Season targeted](07-targeted.jpg) | ![Blossom Season mismatched](07-mismatched.jpg) |

## Incomplete suppression

In these five examples the classifier predicted a different style after intervention, yet visible traces of the original style remain. Inspect the brushwork, mosaic tiles, saturated colors and etched outlines.

| Generator and target style | Baseline | Targeted | Mismatched |
| --- | --- | --- | --- |
| **Nitro-1-PixArt**<br>Van Gogh<br>Mean center, L1 | ![Van Gogh baseline](08-baseline.jpg) | ![Van Gogh targeted](08-targeted.jpg) | ![Van Gogh mismatched](08-mismatched.jpg) |
| **Nitro-1-PixArt**<br>Mosaic<br>Geo. median, JumpReLU | ![Mosaic baseline](09-baseline.jpg) | ![Mosaic targeted](09-targeted.jpg) | ![Mosaic mismatched](09-mismatched.jpg) |
| **Nitro-1-PixArt**<br>Pop Art<br>None, JumpReLU | ![Pop Art baseline](10-baseline.jpg) | ![Pop Art targeted](10-targeted.jpg) | ![Pop Art mismatched](10-mismatched.jpg) |
| **Nitro-1-PixArt**<br>Comic Etch<br>None, JumpReLU | ![Comic Etch baseline](11-baseline.jpg) | ![Comic Etch targeted](11-targeted.jpg) | ![Comic Etch mismatched](11-mismatched.jpg) |
| **Nitro-1-PixArt**<br>Van Gogh<br>Mean center, JumpReLU | ![Van Gogh baseline](12-baseline.jpg) | ![Van Gogh targeted](12-targeted.jpg) | ![Van Gogh mismatched](12-mismatched.jpg) |
