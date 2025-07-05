#!/usr/bin/env python3
"""
HF Space Auto-Deployer - Enhanced Version with Smart App Generation
-----------------------------------------------------------------
공개 Git 레포지토리를 Hugging Face Gradio Space로 자동 변환 및 배포합니다.
레포지토리 분석 후 AI를 통해 실제 동작하는 Gradio 앱을 생성합니다.

필요 환경변수:
- HF_TOKEN: HuggingFace Write Token (필수)
- OPENAI_API_KEY 또는 FRIENDLI_TOKEN: AI 생성용 (권장)
- BAPI_TOKEN: Brave Search API Key (선택)
"""

import os
import sys
import json
import argparse
import subprocess
import tempfile
import textwrap
import requests
import shutil
import time
from pathlib import Path
from typing import Optional, Dict, List, Tuple

import gradio as gr
from huggingface_hub import HfApi, create_repo

# ========== Repository 분석 함수 ========== #
def analyze_repository(src_path: Path) -> Dict:
    """레포지토리 구조와 내용을 분석하여 정보 추출"""
    analysis = {
        "has_requirements": False,
        "has_readme": False,
        "has_setup_py": False,
        "main_language": "python",
        "key_files": [],
        "dependencies": [],
        "description": "",
        "installation_steps": [],
        "usage_examples": [],
        "model_files": [],
        "data_files": [],
        "config_files": [],
        "entry_points": []
    }
    
    # requirements.txt 분석
    req_file = src_path / "requirements.txt"
    if req_file.exists():
        analysis["has_requirements"] = True
        try:
            reqs = req_file.read_text(encoding="utf-8").strip().split("\n")
            analysis["dependencies"] = [r.strip() for r in reqs if r.strip() and not r.startswith("#")]
        except:
            pass
    
    # README 분석
    for readme_name in ["README.md", "readme.md", "README.rst", "README.txt"]:
        readme_file = src_path / readme_name
        if readme_file.exists():
            analysis["has_readme"] = True
            try:
                readme_content = readme_file.read_text(encoding="utf-8")
                analysis["readme_content"] = readme_content[:5000]  # 처음 5000자만
                
                # 설명 추출
                lines = readme_content.split("\n")
                for i, line in enumerate(lines[:10]):
                    if line.strip() and not line.startswith("#") and not line.startswith("!"):
                        analysis["description"] = line.strip()
                        break
                
                # 설치 방법 찾기
                install_section = False
                usage_section = False
                for line in lines:
                    if "install" in line.lower() and "#" in line:
                        install_section = True
                        usage_section = False
                        continue
                    elif "usage" in line.lower() and "#" in line:
                        usage_section = True
                        install_section = False
                        continue
                    elif "#" in line:
                        install_section = False
                        usage_section = False
                    
                    if install_section and line.strip():
                        analysis["installation_steps"].append(line.strip())
                    elif usage_section and line.strip():
                        analysis["usage_examples"].append(line.strip())
            except:
                pass
    
    # 주요 Python 파일 찾기
    py_files = list(src_path.glob("**/*.py"))
    for py_file in py_files[:20]:  # 최대 20개만 분석
        if "__pycache__" not in str(py_file) and ".git" not in str(py_file):
            relative_path = py_file.relative_to(src_path)
            
            # 엔트리 포인트 후보 찾기
            if any(name in py_file.name for name in ["main.py", "app.py", "demo.py", "run.py", "server.py"]):
                analysis["entry_points"].append(str(relative_path))
            
            # 파일 내용 간단히 확인
            try:
                content = py_file.read_text(encoding="utf-8")[:1000]
                if "if __name__" in content and "main" in content:
                    analysis["entry_points"].append(str(relative_path))
                
                # 주요 import 확인
                if any(lib in content for lib in ["torch", "tensorflow", "transformers", "numpy", "pandas", "cv2", "PIL"]):
                    analysis["key_files"].append({
                        "path": str(relative_path),
                        "preview": content[:500]
                    })
            except:
                pass
    
    # 모델 파일 찾기
    model_extensions = [".pth", ".pt", ".ckpt", ".h5", ".pb", ".onnx", ".safetensors"]
    for ext in model_extensions:
        model_files = list(src_path.glob(f"**/*{ext}"))
        for mf in model_files[:5]:
            if ".git" not in str(mf):
                analysis["model_files"].append(str(mf.relative_to(src_path)))
    
    # 설정 파일 찾기
    config_patterns = ["config.json", "config.yaml", "config.yml", "*.json", "*.yaml"]
    for pattern in config_patterns:
        config_files = list(src_path.glob(pattern))
        for cf in config_files[:5]:
            if ".git" not in str(cf):
                analysis["config_files"].append(str(cf.relative_to(src_path)))
    
    return analysis

# ========== Brave Search 헬퍼 ========== #
def search_repo_info(repo_url: str) -> str:
    """Brave Search로 레포지토리 정보 수집"""
    api_key = os.getenv("BAPI_TOKEN")
    if not api_key:
        return ""
    
    api_key = api_key.strip()
    headers = {"X-Subscription-Token": api_key, "Accept": "application/json"}
    
    # 레포지토리 이름 추출
    repo_parts = repo_url.rstrip("/").split("/")
    if len(repo_parts) >= 2:
        repo_name = f"{repo_parts[-2]}/{repo_parts[-1]}"
    else:
        return ""
    
    # 검색 쿼리들
    queries = [
        f'"{repo_name}" github tutorial',
        f'"{repo_name}" usage example',
        f'"{repo_name}" gradio streamlit demo'
    ]
    
    search_results = []
    for query in queries:
        params = {"q": query, "count": 3}
        try:
            resp = requests.get(
                "https://api.search.brave.com/res/v1/web/search",
                headers=headers, 
                params=params, 
                timeout=10
            )
            if resp.status_code == 200:
                results = resp.json().get("web", {}).get("results", [])
                for r in results:
                    search_results.append({
                        "title": r.get("title", ""),
                        "description": r.get("description", ""),
                        "url": r.get("url", "")
                    })
        except:
            continue
    
    # 검색 결과를 텍스트로 변환
    search_text = f"Search results for {repo_name}:\n"
    for r in search_results[:5]:
        search_text += f"\n- {r['title']}: {r['description']}\n"
    
    return search_text

# ========== AI 생성 헬퍼 (개선됨) ========== #
def generate_gradio_app(repo_url: str, analysis: Dict, search_info: str = "") -> Dict:
    """AI로 실제 동작하는 Gradio 앱 생성"""
    
    # 컨텍스트 준비
    context = f"""Repository URL: {repo_url}

Repository Analysis:
- Description: {analysis.get('description', 'N/A')}
- Main Dependencies: {', '.join(analysis['dependencies'][:10])}
- Entry Points: {', '.join(analysis['entry_points'][:5])}
- Model Files: {', '.join(analysis['model_files'][:3])}
- Config Files: {', '.join(analysis['config_files'][:3])}

Key Files Found:
"""
    
    for kf in analysis.get('key_files', [])[:3]:
        context += f"\n--- {kf['path']} ---\n{kf['preview']}\n"
    
    if analysis.get('readme_content'):
        context += f"\n--- README.md (excerpt) ---\n{analysis['readme_content'][:2000]}\n"
    
    if search_info:
        context += f"\n--- Web Search Results ---\n{search_info}\n"
    
    # Installation steps
    if analysis['installation_steps']:
        context += f"\nInstallation Steps:\n"
        for step in analysis['installation_steps'][:5]:
            context += f"- {step}\n"
    
    # Usage examples
    if analysis['usage_examples']:
        context += f"\nUsage Examples:\n"
        for ex in analysis['usage_examples'][:5]:
            context += f"- {ex}\n"
    
    # System prompt
    system_prompt = """You are an expert at creating Gradio apps from GitHub repositories. 
Your task is to generate a complete, working Gradio interface that demonstrates the main functionality of the repository.

CRITICAL REQUIREMENTS:
1. The app.py must be FULLY FUNCTIONAL and runnable
2. DO NOT use 'from agent import' or any repository-specific imports that won't exist
3. Handle errors gracefully with clear user feedback
4. Include API key inputs when external services are required
5. Create intuitive UI components for the main features
6. Include helpful descriptions and examples
7. Always use gradio>=5.35.0
8. If the project requires external APIs (OpenAI, Anthropic, etc), include:
   - API key input fields
   - Clear instructions on how to obtain keys
   - Environment variable setup guidance
   - Graceful handling when keys are missing

For complex projects that require specific setups (like WebAgent with Selenium), create a DEMO interface that:
- Shows what the project does
- Provides example inputs/outputs
- Explains the limitations in the Space environment
- Gives clear instructions for local setup

Based on the repository analysis, create:
1. A working Gradio interface that handles missing model files gracefully
2. Clear instructions for users on how to add required model files
3. Model download helpers or guides when large files are needed
4. Proper imports and initialization
5. Error handling for missing dependencies or models
6. Demo mode when models are not available
7. Clear model setup instructions in the UI

For projects requiring large model files:
- Check if model files exist before using them
- Provide clear download/upload instructions
- Show model status in the UI
- Offer alternative demo mode without models
- Include model URLs or sources when available

Return ONLY valid JSON with these exact keys:
- app_py: Complete Gradio app code
- requirements_txt: All necessary dependencies including gradio>=5.35.0
- summary: Brief description of what the app does"""
    
    # OpenAI 시도
    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        try:
            headers = {
                "Authorization": f"Bearer {openai_key.strip()}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "model": "gpt-4o-mini",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Create a fully functional Gradio app for this repository. IMPORTANT: Do not use 'from agent import' or any local imports that won't exist in the deployed environment. Only use standard libraries and pip-installable packages. For LongAnimation or similar animation projects, create a complete interface with model checking, download instructions, and demo functionality:\n\n{context[:8000]}"}
                ],
                "temperature": 0.3,
                "max_tokens": 4000
            }
            
            r = requests.post(
                "https://api.openai.com/v1/chat/completions",
                json=payload,
                headers=headers,
                timeout=30
            )
            
            if r.status_code == 200:
                response_text = r.json()["choices"][0]["message"]["content"]
                print("✅ OpenAI API로 스마트 앱 생성 성공")
                
                # JSON 파싱 - 더 강력한 처리
                try:
                    # JSON 블록 추출
                    if "```json" in response_text:
                        start = response_text.find("```json") + 7
                        end = response_text.find("```", start)
                        response_text = response_text[start:end].strip()
                    elif "```" in response_text:
                        start = response_text.find("```") + 3
                        end = response_text.find("```", start)
                        response_text = response_text[start:end].strip()
                    
                    # JSON 파싱 시도
                    result = json.loads(response_text)
                    
                    # 필수 키 확인
                    if not all(key in result for key in ["app_py", "requirements_txt", "summary"]):
                        raise ValueError("Missing required keys in response")
                    
                    # Gradio 버전 확인
                    if "gradio" not in result.get("requirements_txt", "").lower():
                        result["requirements_txt"] = "gradio>=5.35.0\n" + result.get("requirements_txt", "")
                    
                    return result
                    
                except (json.JSONDecodeError, ValueError) as e:
                    print(f"⚠️ JSON 파싱 오류: {e}")
                    print(f"응답 내용 일부: {response_text[:200]}...")
                    # 폴백: 분석 기반 템플릿 사용
                    return None
        except Exception as e:
            print(f"⚠️ OpenAI API 오류: {e}")
    
    # Friendli 시도
    friendli_token = os.getenv("FRIENDLI_TOKEN")
    if friendli_token:
        try:
            headers = {
                "Authorization": f"Bearer {friendli_token.strip()}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "model": "meta-llama-3.1-70b-instruct",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Create a Gradio app:\n{context[:6000]}"}
                ],
                "max_tokens": 4000,
                "temperature": 0.3
            }
            
            for endpoint in [
                "https://api.friendli.ai/v1/chat/completions",
                "https://api.friendli.ai/dedicated/v1/chat/completions"
            ]:
                r = requests.post(endpoint, json=payload, headers=headers, timeout=30)
                if r.status_code == 200:
                    response_text = r.json()["choices"][0]["message"]["content"]
                    print("✅ Friendli API로 스마트 앱 생성 성공")
                    
                    if "```json" in response_text:
                        start = response_text.find("```json") + 7
                        end = response_text.find("```", start)
                        response_text = response_text[start:end].strip()
                    
                    result = json.loads(response_text)
                    
                    if "gradio" not in result.get("requirements_txt", "").lower():
                        result["requirements_txt"] = "gradio>=5.35.0\n" + result.get("requirements_txt", "")
                    
                    return result
        except Exception as e:
            print(f"⚠️ Friendli API 오류: {e}")
    
    # 스마트 기본 템플릿 생성
    print("ℹ️ AI API가 없어 스마트 기본 템플릿을 생성합니다.")
    return create_smart_template(repo_url, analysis)

def create_smart_template(repo_url: str, analysis: Dict) -> Dict:
    """분석 결과를 바탕으로 스마트한 기본 템플릿 생성"""
    
    repo_name = Path(repo_url.rstrip("/")).name
    description = analysis.get("description", "A project deployed from GitHub") if analysis else "A project deployed from GitHub"
    
    # WebAgent 특별 처리
    if "webagent" in repo_name.lower() or "web-agent" in repo_name.lower():
        return create_webagent_template(repo_url, repo_name, description, analysis)
    
    # LongAnimation 특별 처리
    if "longanimation" in repo_name.lower() or "animation" in repo_name.lower():
        return create_longanimation_template(repo_url, repo_name, description, analysis)
    
    # 의존성 기반 앱 타입 결정
    deps = " ".join(analysis.get("dependencies", [])) if analysis else ""
    has_ml = any(lib in deps for lib in ["torch", "tensorflow", "transformers", "scikit-learn"])
    has_cv = any(lib in deps for lib in ["cv2", "PIL", "pillow", "opencv"])
    has_nlp = any(lib in deps for lib in ["transformers", "nltk", "spacy"])
    has_audio = any(lib in deps for lib in ["librosa", "soundfile", "pyaudio"])
    
    # 모델 파일이 필요한 프로젝트 확인
    needs_models = (analysis and len(analysis.get("model_files", [])) > 0) or \
                   "model" in repo_name.lower()
    
    # 기본 requirements
    requirements = ["gradio>=5.35.0"]
    if analysis and analysis.get("dependencies"):
        # 주요 의존성만 필터링 (git+ 제외)
        filtered_deps = [dep for dep in analysis["dependencies"][:15] 
                        if not dep.startswith("git+") and not dep.startswith("-e")]
        requirements.extend(filtered_deps)
    
    # 앱 타입별 템플릿 생성
    if needs_models and (has_cv or "animation" in repo_name.lower()):
        # 모델이 필요한 CV/Animation 앱
        model_files_list = []
        if analysis and analysis.get("model_files"):
            model_files_list = analysis.get("model_files", [])[:5]
        model_files_json = json.dumps(model_files_list)
        
        app_code = f'''import gradio as gr
import os
import json
from pathlib import Path

# Repository: {repo_url}
# {description}

# 모델 파일 체크
MODEL_FILES = {model_files_json}
REQUIRED_MODELS = [
    "lineart_extractor/annotator/ckpts/sk_model.pth",
    "lineart_extractor/annotator/ckpts/sk_model2.pth",
    "inference/encoded.pt"
]

def check_models():
    """필요한 모델 파일 확인"""
    missing = []
    for model in REQUIRED_MODELS:
        if not os.path.exists(model):
            missing.append(model)
    return missing

def download_models():
    """모델 다운로드 가이드"""
    return """
    ## 📥 Model Files Required
    
    This application requires pre-trained model files that are too large for automatic deployment.
    
    **Missing model files:**
    - `lineart_extractor/annotator/ckpts/sk_model.pth`
    - `lineart_extractor/annotator/ckpts/sk_model2.pth`
    - `inference/encoded.pt`
    
    **How to add model files:**
    
    1. **Option 1: Upload via Files tab**
       - Download models from the original repository
       - Go to Files tab in this Space
       - Create necessary directories
       - Upload model files to correct paths
    
    2. **Option 2: Use git-lfs**
       ```bash
       # Clone your Space
       git clone https://huggingface.co/spaces/YOUR_SPACE
       cd YOUR_SPACE
       
       # Create directories
       mkdir -p lineart_extractor/annotator/ckpts
       mkdir -p inference
       
       # Copy model files
       # Upload using git-lfs
       git lfs track "*.pth" "*.pt"
       git add .
       git commit -m "Add model files"
       git push
       ```
    
    3. **Option 3: Download from URL**
       - Add download code in app.py
       - Use wget or requests to fetch models
       - Store in persistent storage
    
    **Original Repository:** [{repo_url}]({repo_url})
    """

def process_animation(image, style="anime", duration=2.0):
    """애니메이션 처리 함수"""
    # 모델 체크
    missing = check_models()
    if missing:
        return None, download_models()
    
    if image is None:
        return None, "Please upload an image"
    
    # 여기에 실제 애니메이션 처리 로직
    # LongAnimation의 경우 복잡한 파이프라인이 필요
    
    info = f"""
    ## Demo Mode
    
    **Input received!**
    - Style: {style}
    - Duration: {duration}s
    
    **Note:** Full animation generation requires:
    1. Model files (see above)
    2. GPU resources
    3. Complete pipeline setup
    
    This is a demo interface. For full functionality:
    - Add required model files
    - Ensure GPU is available
    - Implement the complete pipeline from the repository
    """
    
    return image, info

# Gradio 인터페이스
with gr.Blocks(title="{repo_name}") as demo:
    gr.Markdown(f"""
    # 🎬 {repo_name.replace("-", " ").title()}
    
    {description}
    
    This space was created from: [{repo_url}]({repo_url})
    
    ⚠️ **Important**: This application requires model files that need to be manually added.
    """)
    
    # 모델 상태 체크
    missing_models = check_models()
    if missing_models:
        gr.Markdown(f"""
        ### ❌ Missing Model Files
        
        The following files are required but not found:
        {chr(10).join(f"- `{m}`" for m in missing_models)}
        
        Please see the instructions below to add them.
        """)
    
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(label="Input Image", type="pil")
            
            style_dropdown = gr.Dropdown(
                choices=["anime", "cartoon", "realistic"],
                value="anime",
                label="Animation Style"
            )
            
            duration_slider = gr.Slider(
                minimum=0.5,
                maximum=5.0,
                value=2.0,
                step=0.5,
                label="Duration (seconds)"
            )
            
            process_btn = gr.Button("🎬 Generate Animation", variant="primary")
        
        with gr.Column():
            output_animation = gr.Image(label="Generated Animation")
            output_info = gr.Markdown(label="Status")
    
    # 모델 다운로드 가이드
    with gr.Accordion("📥 Model Setup Guide", open=bool(missing_models)):
        gr.Markdown(download_models())
    
    # 예제
    gr.Examples(
        examples=[],  # 예제 이미지 경로
        inputs=input_image
    )
    
    process_btn.click(
        fn=process_animation,
        inputs=[input_image, style_dropdown, duration_slider],
        outputs=[output_animation, output_info]
    )

if __name__ == "__main__":
    demo.launch()
'''
    
    elif has_nlp:
        # NLP 앱
        app_code = f'''import gradio as gr

# Repository: {repo_url}
# {description}

def process_text(text, max_length=100):
    """텍스트 처리 함수 - 실제 구현으로 교체 필요"""
    if not text:
        return "Please enter some text"
    
    # 여기에 실제 NLP 처리 로직 구현
    # 예: 모델 로드, 토큰화, 추론 등
    
    # 데모용 간단한 처리
    word_count = len(text.split())
    char_count = len(text)
    
    result = f"""
    **Analysis Results:**
    - Word count: {word_count}
    - Character count: {char_count}
    - Average word length: {char_count/max(word_count, 1):.1f}
    
    (Replace this with actual NLP processing)
    """
    
    return result

# Gradio 인터페이스 생성
with gr.Blocks(title="{repo_name}") as demo:
    gr.Markdown(f"""
    # {repo_name.replace("-", " ").title()}
    
    {description}
    
    This space was created from: [{repo_url}]({repo_url})
    """)
    
    with gr.Row():
        with gr.Column():
            input_text = gr.Textbox(
                label="Input Text",
                placeholder="Enter your text here...",
                lines=5
            )
            max_length = gr.Slider(
                minimum=10, 
                maximum=500, 
                value=100,
                label="Max Length"
            )
            process_btn = gr.Button("Process Text", variant="primary")
        
        with gr.Column():
            output_text = gr.Markdown(label="Results")
    
    # 예제 추가
    gr.Examples(
        examples=[
            "This is a sample text for processing.",
            "Gradio makes it easy to create ML demos!"
        ],
        inputs=input_text
    )
    
    process_btn.click(
        fn=process_text,
        inputs=[input_text, max_length],
        outputs=output_text
    )

if __name__ == "__main__":
    demo.launch()
'''
    
    else:
        # 일반 앱
        app_code = f'''import gradio as gr

# Repository: {repo_url}
# {description}

def main_function(input_data):
    """메인 처리 함수 - 실제 구현으로 교체 필요"""
    if not input_data:
        return "Please provide input"
    
    # 여기에 실제 처리 로직 구현
    # 레포지토리의 주요 기능을 구현하세요
    
    result = f"""
    **Processed successfully!**
    
    Input received: {input_data}
    # analysis가 있으면 추가 정보 포함
    if analysis and analysis.get('entry_points'):
        result += f"""

**Repository Files Available:**
{chr(10).join('- ' + f for f in analysis.get('entry_points', [])[:5])}"""
    
    return result
    
    return result

# Gradio 인터페이스 생성
with gr.Blocks(title="{repo_name}") as demo:
    gr.Markdown(f"""
    # {repo_name.replace("-", " ").title()}
    
    {description}
    
    This space was created from: [{repo_url}]({repo_url})
    
    ## How to use
    1. Check the Files tab to see all uploaded files
    2. Implement the main functionality in this app.py
    3. Update requirements.txt if needed
    """)
    
    with gr.Row():
        with gr.Column():
            input_data = gr.Textbox(
                label="Input",
                placeholder="Enter your input here...",
                lines=3
            )
            process_btn = gr.Button("Process", variant="primary")
        
        with gr.Column():
            output_data = gr.Markdown(label="Output")
    
    # 추가 정보 (analysis가 있는 경우만)
    if analysis:
        with gr.Accordion("Repository Information", open=False):
            gr.Markdown(f"""
            **Dependencies found:** {', '.join(analysis.get('dependencies', ['None'])[:10])}
            
            **Key files:** {', '.join(f for f in analysis.get('entry_points', ['None'])[:5])}
            
            **Model files:** {', '.join(analysis.get('model_files', ['None'])[:3])}
            """)
    
    process_btn.click(
        fn=main_function,
        inputs=input_data,
        outputs=output_data
    )

if __name__ == "__main__":
    demo.launch()
'''
def create_longanimation_template(repo_url: str, repo_name: str, description: str, analysis: Dict) -> Dict:
    """LongAnimation 전용 템플릿"""
    app_code = '''import gradio as gr
import os
import torch
import numpy as np
from PIL import Image
import json
import tempfile
from pathlib import Path
import cv2

# Check GPU availability
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Model files and paths
REQUIRED_MODELS = {
    "CogVideoX": "pretrained_weights/CogVideoX1.5-5B-I2V",
    "VideoXL": "pretrained_weights/videoxl",
    "LongAnimation": "pretrained_weights/longanimation",
    "SketchDiT": "pretrained_weights/longanimation/sketchdit_checkpoint.pth",
    "DGLM": "pretrained_weights/longanimation/dglm_checkpoint.pth"
}

def check_models():
    """Check if all required model files exist"""
    missing = []
    for name, path in REQUIRED_MODELS.items():
        if not os.path.exists(path):
            missing.append(f"{name}: {path}")
    return missing

def download_models_guide():
    """Return detailed instructions for downloading models"""
    return """
## 📥 Required Model Files

This application requires several pre-trained models for LongAnimation:

### 1. CogVideoX-1.5 I2V Model
- Download from: [HuggingFace](https://huggingface.co/THUDM/CogVideoX1.5-5B-I2V)
- Place in: `pretrained_weights/CogVideoX1.5-5B-I2V/`

### 2. Video-XL Model (Long Video Understanding)
- Download from: [HuggingFace](https://huggingface.co/sy1998/Video_XL/tree/main)
- Place in: `pretrained_weights/videoxl/`

### 3. LongAnimation Models (SketchDiT + DGLM)
- Download from: [HuggingFace](https://huggingface.co/CNcreator0331/LongAnimation/tree/main)
- Place in: `pretrained_weights/longanimation/`

### Quick Setup Commands:
```bash
# Create directories
mkdir -p pretrained_weights

# Download using git-lfs
cd pretrained_weights
git clone https://huggingface.co/THUDM/CogVideoX1.5-5B-I2V
git clone https://huggingface.co/sy1998/Video_XL videoxl
git clone https://huggingface.co/CNcreator0331/LongAnimation longanimation
```

**Note**: These models are large (several GB each). Ensure sufficient storage.
"""

class LongAnimationProcessor:
    def __init__(self):
        self.models_loaded = False
        
    def load_models(self):
        """Load all required models"""
        if self.models_loaded:
            return True
            
        try:
            missing = check_models()
            if missing:
                return False
            
            print("Models would be loaded here in production")
            self.models_loaded = True
            return True
            
        except Exception as e:
            print(f"Error loading models: {e}")
            return False

processor = LongAnimationProcessor()

def extract_lineart_from_video(video_path):
    """Extract lineart frames from input video"""
    frames = []
    cap = cv2.VideoCapture(video_path)
    
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Convert to grayscale for lineart effect
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        pil_image = Image.fromarray(edges)
        frames.append(pil_image)
        
        frame_count += 1
        if frame_count >= 100:  # Limit for demo
            break
    
    cap.release()
    return frames

def process_animation(character_design, lineart_sequence, video_length, guidance_scale, num_inference_steps, seed):
    """Main processing function for LongAnimation"""
    
    # Check models
    missing = check_models()
    if missing:
        error_msg = "### ❌ Missing Model Files\\n\\n"
        error_msg += "The following models are required but not found:\\n"
        for m in missing:
            error_msg += f"- {m}\\n"
        error_msg += "\\n" + download_models_guide()
        return None, error_msg
    
    # Validate inputs
    if character_design is None:
        return None, "Please upload a character design image"
    
    if lineart_sequence is None:
        return None, "Please upload a lineart sequence (video or images)"
    
    try:
        # Demo processing
        output_frames = []
        
        # For demo, create a simple visualization
        result = Image.new('RGB', (512, 512), (255, 255, 255))
        
        status = f"""✅ Demo Mode Active

**Input Received:**
- Character Design: ✓
- Lineart Sequence: ✓
- Video Length: {video_length} frames
- Guidance Scale: {guidance_scale}
- Inference Steps: {num_inference_steps}
- Seed: {seed}

**Note:** This is a demo visualization. For actual animation generation:
1. Add the required model files
2. Ensure GPU is available (currently using {device})
3. The full pipeline will generate color-consistent animations

Original repository: ''' + repo_url + '''
"""
        
        return result, status
        
    except Exception as e:
        return None, f"Error during processing: {str(e)}"

# Gradio Interface
with gr.Blocks(title="LongAnimation", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🎬 LongAnimation: Long Animation Generation with Dynamic Global-Local Memory
    
    <div style="text-align: center;">
        <a href="https://cn-makers.github.io/long_animation_web/" target="_blank">[Demo Page]</a> •
        <a href="https://arxiv.org/abs/2507.01945" target="_blank">[Paper]</a> •
        <a href="''' + repo_url + '''" target="_blank">[GitHub]</a>
    </div>
    
    Generate long, color-consistent animations from lineart sequences and character designs.
    This method uses Dynamic Global-Local Memory (DGLM) to maintain color consistency across long sequences.
    """)
    
    # Model status check
    missing_models = check_models()
    if missing_models:
        gr.Markdown("""
        ### ⚠️ Model Files Required
        
        Some model files are missing. Please see the setup instructions below.
        """)
    else:
        gr.Markdown("### ✅ All models are ready!")
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 🎨 Input Settings")
            
            character_design = gr.Image(
                label="Character Design",
                type="pil",
                elem_id="character_design"
            )
            
            lineart_sequence = gr.File(
                label="Lineart Sequence",
                file_types=["video", "image"],
                elem_id="lineart_input"
            )
            
            with gr.Accordion("Advanced Settings", open=False):
                video_length = gr.Slider(
                    minimum=1,
                    maximum=100,
                    value=14,
                    step=1,
                    label="Video Length (frames)"
                )
                
                guidance_scale = gr.Slider(
                    minimum=1.0,
                    maximum=20.0,
                    value=7.5,
                    step=0.5,
                    label="Guidance Scale"
                )
                
                num_inference_steps = gr.Slider(
                    minimum=10,
                    maximum=100,
                    value=50,
                    step=5,
                    label="Inference Steps"
                )
                
                seed = gr.Number(
                    label="Seed",
                    value=42
                )
            
            generate_btn = gr.Button("🎬 Generate Animation", variant="primary", size="lg")
        
        with gr.Column(scale=1):
            gr.Markdown("### 🎥 Output")
            
            output_video = gr.Image(label="Generated Animation", elem_id="output_video")
            output_status = gr.Markdown(elem_id="status")
    
    # Model setup instructions
    with gr.Accordion("📥 Model Setup Instructions", open=bool(missing_models)):
        gr.Markdown(download_models_guide())
    
    # Technical details
    with gr.Accordion("📚 Technical Details", open=False):
        gr.Markdown("""
        ### How LongAnimation Works:
        
        1. **SketchDiT**: Extracts hybrid reference features
        2. **DGLM**: Maintains long-term color consistency
        3. **Color Consistency Reward**: Refines colors
        4. **CogVideoX-1.5**: Generates final animation
        
        ### Citation:
        ```bibtex
        @misc{chen2025longanimation,
            title={LongAnimation: Long Animation Generation with Dynamic Global-Local Memory},
            author={Nan Chen and Mengqi Huang and Yihao Meng and Zhendong Mao},
            year={2025},
            eprint={2507.01945},
            archivePrefix={arXiv}
        }
        ```
        """)
    
    # Event handlers
    generate_btn.click(
        fn=process_animation,
        inputs=[
            character_design,
            lineart_sequence,
            video_length,
            guidance_scale,
            num_inference_steps,
            seed
        ],
        outputs=[output_video, output_status]
    )

# Launch the app
if __name__ == "__main__":
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    
    demo.launch()
'''
    
    requirements = """gradio>=5.35.0
torch>=2.0.0
torchvision>=0.15.0
opencv-python>=4.8.0
numpy>=1.24.0
Pillow>=10.0.0
tqdm
einops
accelerate
omegaconf
scipy
scikit-image
matplotlib
imageio
imageio-ffmpeg
huggingface-hub"""
    
    return {
        "app_py": app_code,
        "requirements_txt": requirements,
        "summary": "LongAnimation interface with complete model management and demo functionality"
    }

# ========== 메인 배포 함수 (개선됨) ========== #
def deploy(repo_url: str, hf_token: str, private: bool = False) -> tuple:
    """레포지토리를 스마트하게 분석하여 Gradio Space로 배포
    
    Returns:
        tuple: (space_url, analysis_dict) - Space URL과 분석 결과
    """
    
    # 토큰 정리
    hf_token = hf_token.strip()
    if not hf_token.startswith("hf_"):
        raise ValueError("잘못된 토큰 형식입니다. 'hf_'로 시작해야 합니다.")
    
    # HF API 초기화
    api = HfApi(token=hf_token)
    
    # 사용자 정보 및 Space 이름 생성
    try:
        user_info = api.whoami()
        user = user_info["name"]
    except Exception as e:
        raise RuntimeError(f"HuggingFace 인증 실패: {e}")
    
    # Space 이름 정리
    repo_name = Path(repo_url.rstrip("/")).name.lower()
    repo_name = repo_name.replace(".", "-").replace("_", "-")[:32]
    space_id = f"{user}/{repo_name}-space"
    
    print(f"\n📦 Space ID: {space_id}")
    
    # Space 생성
    try:
        create_repo(
            repo_id=space_id,
            repo_type="space",
            space_sdk="gradio",
            private=private,
            token=hf_token,
            exist_ok=True
        )
        print("✅ Space 생성 완료")
    except Exception as e:
        print(f"⚠️ Space 생성 오류: {e}")
        if "already exists" not in str(e):
            raise
    
    with tempfile.TemporaryDirectory() as work_dir:
        work_path = Path(work_dir)
        
        # 원본 레포지토리 클론
        print("\n📥 레포지토리 클론 중...")
        src_path = work_path / "source"
        
        try:
            import git
            git.Repo.clone_from(repo_url, src_path, depth=1)
            print("✅ 레포지토리 클론 완료")
            
            # LFS 파일 다운로드 시도
            try:
                repo = git.Repo(src_path)
                repo.git.lfs('pull')
                print("✅ LFS 파일 다운로드 시도")
            except:
                pass
                
        except Exception as e:
            print(f"❌ 레포 클론 실패: {e}")
            raise
        
        # 레포지토리 분석
        print("\n🔍 레포지토리 구조 분석 중...")
        analysis = analyze_repository(src_path)
        
        # 웹 검색으로 추가 정보 수집
        print("🔍 추가 정보 검색 중...")
        search_info = search_repo_info(repo_url)
        
        # AI로 Gradio 앱 생성
        print("\n🤖 스마트 Gradio 앱 생성 중...")
        generated = generate_gradio_app(repo_url, analysis, search_info)
        
        if generated and isinstance(generated, dict) and "app_py" in generated:
            app_content = generated.get("app_py", "")
            requirements_content = generated.get("requirements_txt", "gradio>=5.35.0")
            summary = generated.get("summary", "")
            print(f"✅ {summary}")
        else:
            # 폴백: 분석 기반 템플릿
            print("ℹ️ 스마트 템플릿 생성 중...")
            template = create_smart_template(repo_url, analysis)
            app_content = template["app_py"]
            requirements_content = template["requirements_txt"]
            print(f"✅ {template.get('summary', 'Template created')}")
        
        # analysis를 deploy 함수 전체에서 사용할 수 있도록 보장
        
        # README.md 생성
        readme_content = f"""---
title: {repo_name.replace("-", " ").title()}
emoji: 🚀
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: "5.35.0"
app_file: app.py
pinned: false
---

# {repo_name.replace("-", " ").title()}

{analysis.get('description', 'Deployed from GitHub repository')}

Deployed from: {repo_url}

## Features
This Space provides a Gradio interface for the repository's main functionality.

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference
"""
        
        # 파일 업로드 준비
        print("\n📤 Space에 파일 업로드 중...")
        
        upload_dir = work_path / "upload"
        upload_dir.mkdir(exist_ok=True)
        
        # 필수 파일 저장
        (upload_dir / "app.py").write_text(app_content, encoding="utf-8")
        (upload_dir / "requirements.txt").write_text(requirements_content, encoding="utf-8")
        (upload_dir / "README.md").write_text(readme_content, encoding="utf-8")
        
        # 원본 파일들 복사 (선택적)
        files_to_copy = []
        
        # 설정 파일들 복사
        for config_file in analysis.get("config_files", [])[:5]:
            src_file = src_path / config_file
            if src_file.exists() and src_file.stat().st_size < 1024 * 1024:  # 1MB 이하
                files_to_copy.append(config_file)
        
        # 주요 Python 파일들 복사 (라이브러리로 사용될 수 있는 것들)
        for py_file in analysis.get("key_files", [])[:10]:
            if isinstance(py_file, dict):
                py_path = py_file.get("path", "")
            else:
                py_path = py_file
            
            if py_path and not py_path.startswith("test"):
                src_file = src_path / py_path
                if src_file.exists() and src_file.stat().st_size < 500 * 1024:  # 500KB 이하
                    files_to_copy.append(py_path)
        
        # 파일 복사
        for file_path in files_to_copy:
            try:
                src_file = src_path / file_path
                dst_file = upload_dir / file_path
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dst_file)
                print(f"  ✓ {file_path}")
            except Exception as e:
                print(f"  ⚠️ {file_path} 복사 실패: {e}")
        
        # 한 번에 업로드
        try:
            api.upload_folder(
                folder_path=upload_dir,
                repo_id=space_id,
                repo_type="space",
                commit_message="Smart deployment with AI-generated Gradio app",
                ignore_patterns=["*.pyc", "__pycache__", ".git*", ".DS_Store"]
            )
            print(f"\n✅ 스마트 배포 완료!")
        except Exception as e:
            if "429" in str(e):
                raise RuntimeError("Rate limit에 걸렸습니다. 1시간 후 다시 시도해주세요.")
            else:
                raise
    
    return f"https://huggingface.co/spaces/{space_id}", analysis

# ========== Gradio UI ========== #
def launch_deploy(repo_url: str, private: bool) -> str:
    """Gradio UI에서 호출되는 배포 함수"""
    
    # 토큰 가져오기 - OAuth 제거하고 환경변수만 사용
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        hf_token = hf_token.strip()
    
    if not hf_token:
        return """### ❌ 인증 필요

HuggingFace 토큰이 필요합니다. Space Settings에서 HF_TOKEN을 설정하세요."""
    
    # URL 검증
    repo_url = repo_url.strip()
    if not repo_url:
        return "### ❌ Repository URL을 입력해주세요."
    
    if not repo_url.startswith(("https://github.com/", "http://github.com/")):
        return "### ❌ GitHub URL 형식으로 입력해주세요."
    
    # 배포 실행
    try:
        result = deploy(repo_url, hf_token, private)
        if isinstance(result, tuple):
            space_url, analysis = result
        else:
            # 하위 호환성
            space_url = result
            analysis = {}
        
        # 레포지토리 이름 추출
        repo_parts = repo_url.rstrip("/").split("/")
        repo_name = repo_parts[-1] if repo_parts else "repository"
        owner = repo_parts[-2] if len(repo_parts) > 1 else "user"
        
        # 배포 결과 상세 정보 생성
        result_message = f"""### ✅ 스마트 Space 배포 완료! 🎉

**Space URL**: [{space_url}]({space_url})

---

## 📋 배포된 Space 정보

**원본 Repository**: [{owner}/{repo_name}]({repo_url})
**배포 상태**: ✅ 성공

## 🚀 사용 방법

### 1. Space 접속
- 위 링크를 클릭하여 Space에 접속합니다
- 처음 접속시 2-3분 정도 빌드 시간이 필요합니다
- 빌드 상태는 Logs 탭에서 확인 가능합니다

### 2. 기능 확인
AI가 분석한 레포지토리 특성에 따라 다음 인터페이스가 생성되었습니다:
"""
        
        # 레포지토리 타입별 사용 안내
        if "webagent" in repo_name.lower():
            result_message += """
- **WebAgent 데모 인터페이스**
  - 웹 자동화 작업을 시뮬레이션하는 데모
  - 실제 브라우저 자동화는 로컬 환경에서만 가능
  - Task 입력 → 예상 동작 확인 가능
"""
        elif "vision" in repo_name.lower() or "image" in repo_name.lower():
            result_message += """
- **이미지 처리 인터페이스**
  - 이미지 업로드 → 처리 → 결과 확인
  - 지원 형식: PNG, JPG, GIF
  - 실시간 미리보기 제공
"""
        elif "nlp" in repo_name.lower() or "text" in repo_name.lower() or "language" in repo_name.lower():
            result_message += """
- **텍스트 처리 인터페이스**
  - 텍스트 입력 → 분석/생성 → 결과 출력
  - 다양한 파라미터 조정 가능
  - 예제 텍스트 제공
"""
        else:
            result_message += """
- **범용 처리 인터페이스**
  - 입력 → 처리 → 출력 구조
  - 레포지토리의 주요 기능 접근 가능
"""

        result_message += """
### 3. 외부 API 설정 (필요한 경우)

이 Space가 정상 작동하려면 다음 API 키가 필요할 수 있습니다:
"""
        
        # API 키 필요성 체크
        api_requirements = []
        if "openai" in repo_name.lower() or "gpt" in repo_name.lower():
            api_requirements.append("- **OPENAI_API_KEY**: OpenAI API 키")
        if "anthropic" in repo_name.lower() or "claude" in repo_name.lower():
            api_requirements.append("- **ANTHROPIC_API_KEY**: Anthropic API 키")
        if "huggingface" in repo_name.lower() or "transformers" in repo_name.lower():
            api_requirements.append("- **HF_TOKEN**: Hugging Face 토큰 (모델 다운로드용)")
        
        # 모델 파일 필요성 체크 및 안내 추가
        model_requirements = []
        if analysis.get("model_files") or "animation" in repo_name.lower() or "model" in repo_name.lower():
            model_requirements.append("""
### 4. 모델 파일 설정 (필수)

이 Space는 대용량 모델 파일이 필요합니다:

**누락된 파일들:**
- 모델 체크포인트 파일 (.pth, .pt, .ckpt)
- 학습된 가중치 파일
- 설정 파일

**모델 파일 추가 방법:**

1. **Files 탭에서 업로드**
   - Space의 Files 탭 클릭
   - 필요한 디렉토리 생성
   - 모델 파일 업로드

2. **Git LFS 사용**
   ```bash
   git clone https://huggingface.co/spaces/YOUR_SPACE
   cd YOUR_SPACE
   git lfs track "*.pth" "*.pt" "*.ckpt"
   git add .
   git commit -m "Add model files"
   git push
   ```

3. **자동 다운로드 코드 추가**
   - app.py에 wget/requests 코드 추가
   - 모델 URL에서 자동 다운로드

⚠️ **중요**: 모델 파일 없이는 주요 기능이 작동하지 않습니다!
""")
        
        if model_requirements:
            result_message += "\n" + "\n".join(model_requirements) + "\n"

        result_message += """
## 🛠️ 커스터마이징

### Files 탭에서 수정 가능한 파일들:
1. **app.py** - 메인 Gradio 인터페이스
   - UI 레이아웃 변경
   - 기능 추가/수정
   - 파라미터 조정

2. **requirements.txt** - 의존성 관리
   - 필요한 라이브러리 추가
   - 버전 지정

3. **기타 파일들** - 원본 레포지토리에서 복사된 파일들
   - 설정 파일
   - 유틸리티 모듈
   - 데이터 파일

## 🔍 문제 해결

### 빌드 실패시:
1. Logs 탭에서 오류 메시지 확인
2. requirements.txt에서 의존성 확인
3. app.py의 import 문 검토

### 기능 작동 안할 때:
1. 필요한 API 키 설정 확인
2. 입력 형식이 올바른지 확인
3. 모델 파일이 필요한 경우 다운로드 상태 확인

### 성능 문제:
- Free tier는 리소스가 제한됩니다
- 대용량 모델은 로딩이 느릴 수 있습니다
- Persistent Storage 활성화 권장

## 📚 추가 리소스

- [원본 Repository]({repo_url})
- [Gradio 문서](https://gradio.app/docs)
- [HuggingFace Spaces 가이드](https://huggingface.co/docs/hub/spaces)

---

**💡 팁**: Space가 잘 작동하면 하트♥를 눌러주세요!"""
        
        return result_message
        
    except Exception as e:
        error_msg = str(e)
        
        if "Rate limit" in error_msg:
            return """### ⚠️ Rate Limit 초과

1시간 후에 다시 시도해주세요."""
        else:
            return f"""### ❌ 배포 오류

**오류 내용:**
```
{error_msg}
```"""

# ========== UI 생성 ========== #
def create_ui():
    """Gradio UI 생성"""
    
    with gr.Blocks(
        title="HF Space Auto-Deployer",
        theme=gr.themes.Soft(),
        css="""
        .main-container { 
            max-width: 900px; 
            margin: 0 auto; 
            padding: 20px;
        }
        .header {
            text-align: center;
            margin-bottom: 30px;
            padding: 30px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border-radius: 15px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        }
        .feature-box {
            background: #f8f9fa;
            padding: 20px;
            border-radius: 10px;
            margin: 15px 0;
            border-left: 4px solid #667eea;
        }
        """
    ) as demo:
        with gr.Column(elem_classes="main-container"):
            # 헤더
            gr.HTML("""
            <div class="header">
                <h1>🚀 Smart GitHub → HuggingFace Space</h1>
                <p>AI가 레포지토리를 분석하여 최적의 Gradio 앱을 자동 생성합니다</p>
            </div>
            """)
            
            # 기능 소개
            gr.HTML("""
            <div class="feature-box">
                <h3>✨ 스마트 기능</h3>
                <ul>
                    <li>🔍 레포지토리 구조 자동 분석</li>
                    <li>🤖 AI가 맞춤형 Gradio 인터페이스 생성</li>
                    <li>📦 필요한 파일과 의존성 자동 설정</li>
                    <li>🚀 즉시 실행 가능한 데모 앱 생성</li>
                </ul>
            </div>
            """)
            
            # 환경변수 상태
            env_status = []
            if os.getenv("HF_TOKEN"):
                env_status.append("✅ HF_TOKEN")
            else:
                env_status.append("❌ HF_TOKEN 미설정")
            if os.getenv("OPENAI_API_KEY"):
                env_status.append("✅ OpenAI API")
            elif os.getenv("FRIENDLI_TOKEN"):
                env_status.append("✅ Friendli API")
            else:
                env_status.append("⚠️ AI API 미설정 (스마트 템플릿 사용)")
            
            # HF Token 입력 안내
            if not os.getenv("HF_TOKEN"):
                gr.HTML("""
                <div class="feature-box" style="background-color: #fff3cd; border-left-color: #ffc107;">
                    <h3>⚠️ HF_TOKEN 설정 필요</h3>
                    <p><strong>Space Settings → Variables and secrets</strong>에서 설정하세요:</p>
                    <ol>
                        <li><a href="https://huggingface.co/settings/tokens" target="_blank">토큰 생성 페이지</a>에서 Write 권한 토큰 생성</li>
                        <li>Space Settings에서 <code>HF_TOKEN</code> = <code>hf_xxxxx...</code> 추가</li>
                        <li>Space 재시작</li>
                    </ol>
                </div>
                """)
            
            # 입력 필드
            with gr.Group():
                repo_input = gr.Textbox(
                    label="📦 GitHub Repository URL",
                    placeholder="https://github.com/username/repository",
                    info="Public repository URL을 입력하세요",
                    lines=1
                )
                
                private_checkbox = gr.Checkbox(
                    label="🔒 Private Space로 생성",
                    value=False,
                    info="체크하면 본인만 접근 가능한 Space가 생성됩니다"
                )
            
            # 배포 버튼
            deploy_btn = gr.Button(
                "🚀 스마트 Space 생성하기",
                variant="primary",
                size="lg"
            )
            
            # 결과 출력
            output_status = gr.Markdown()
            
            # 예시
            gr.Markdown("""
            ### 💡 지원되는 Repository 타입
            - 🖼️ **Computer Vision**: 이미지 처리, 객체 감지, 스타일 변환
            - 📝 **NLP**: 텍스트 생성, 번역, 감정 분석
            - 🎵 **Audio**: 음성 인식, 음악 생성, 오디오 처리
            - 📊 **Data Science**: 데이터 분석, 시각화
            - 🤖 **Machine Learning**: 모델 추론, 예측
            """)
        
        # 이벤트 연결
        deploy_btn.click(
            fn=launch_deploy,
            inputs=[repo_input, private_checkbox],
            outputs=output_status
        )
    
    return demo

# ========== 메인 실행 ========== #
def main():
    """메인 실행 함수"""
    parser = argparse.ArgumentParser(description="Smart GitHub to HF Space deployer")
    parser.add_argument("--repo_url", help="GitHub repository URL")
    parser.add_argument("--hf_token", help="HuggingFace write token")
    parser.add_argument("--private", action="store_true", help="Create private Space")
    parser.add_argument("--no-ui", action="store_true", help="Run without UI")
    
    args = parser.parse_args()
    
    if args.no_ui and args.repo_url and args.hf_token:
        try:
            url = deploy(args.repo_url, args.hf_token, args.private)
            print(f"\n✅ 스마트 배포 성공: {url}")
        except Exception as e:
            print(f"\n❌ 배포 실패: {e}", file=sys.stderr)
            sys.exit(1)
    else:
        print("\n" + "="*60)
        print("🚀 Smart HF Space Auto-Deployer 시작")
        print("="*60 + "\n")
        
        demo = create_ui()
        demo.launch(
            share=False,
            server_name="0.0.0.0",
            server_port=7860
        )

if __name__ == "__main__":
    main()
    