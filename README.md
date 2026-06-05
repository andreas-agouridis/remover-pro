# Remover Pro 🚀

**Remover Pro** is a high-performance, AI-powered background removal tool for both **images** and **videos**. Built with Python (FastAPI) and powered by the advanced `u2net` models, it offers professional-grade background removal directly in your browser.

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.8%2B-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688.svg)

<img width="1902" height="934" alt="image" src="https://github.com/user-attachments/assets/1b04de51-f222-4f65-a49d-c33a9f2facd9" />


## ✨ Features

- 🖼️ **Image Background Removal**: Supports PNG, JPG, WEBP with high precision.
- 🎞️ **Video Background Removal**: 
    - **Transparent Mode**: Export as WebM with alpha channel.
    - **Solid Color Mode**: Export as MP4 with custom background colors.
- 📦 **Batch Processing**: Process multiple images simultaneously.
- ⚡ **Performance Optimized**: Local processing with CPU/GPU support (via `rembg`).
- 🔒 **Privacy Focused**: Your files are processed locally and never stored permanently.
- 📱 **Responsive UI**: Modern, dark-themed interface works on all devices.

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- FFmpeg (required for video processing)

### Setup
1. Clone the repository:
   ```bash
   git clone https://github.com/andreas-agouridis/remover-pro.git
   cd remover-pro
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the application:
   ```bash
   python main.py
   ```
   The application will be available at `http://127.0.0.1:8000`.

## 📂 Project Structure

- `main.py`: The FastAPI backend handling processing jobs.
- `static/index.html`: The modern frontend interface.
- `uploads/`: Temporary storage for uploaded files.
- `results/`: Storage for processed files.

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.

## 🤝 Contributing

Contributions are welcome! Feel free to open issues or submit pull requests.

---
Built with ❤️ by [Andreas Agouridis](https://github.com/andreas-agouridis)
