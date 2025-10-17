# Neural Style Transfer

Transform images by applying artistic styles from famous paintings using deep neural networks.

## Overview

Neural Style Transfer uses CNNs to blend the content of one image with the style of another, creating stunning artistic results.

## Features

- 🎨 **Artistic Styles**: Apply styles from famous artworks
- ⚡ **Fast Transfer**: Optimized inference
- 🖼️ **High Quality**: Beautiful, high-resolution results
- 🎯 **Multiple Algorithms**: NST, Fast NST, AdaIN
- 🔧 **Customizable**: Adjust style strength and parameters
- 📹 **Video Support**: Style transfer for videos

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from style_transfer import StyleTransfer

# Initialize
st = StyleTransfer()

# Transfer style
result = st.transfer_style(
    content_image='photo.jpg',
    style_image='starry_night.jpg',
    alpha=0.7
)

# Save result
st.save_image(result, 'stylized_output.jpg')
```

## Applications

- 🎨 **Art Creation**: Generate unique artwork
- 📱 **Photo Editing**: Artistic filters for apps
- 🎬 **Video Production**: Stylize video content
- 🎮 **Gaming**: Dynamic art style rendering

## License

MIT License

