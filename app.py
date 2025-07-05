import gradio as gr
from huggingface_hub import HfApi, create_repo
from git import Repo
import uuid 
from slugify import slugify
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

# ========== LFS 처리 함수 (첫 번째 코드에서) ========== #
def is_lfs_pointer_file(filepath):
    """Check if a file is a Git LFS pointer file."""
    try:
        with open(filepath, 'rb') as f:
            header = f.read(100)
            return header.startswith(b'version https://git-lfs.github.com/spec/v1')
    except:
        return False

def remove_lfs_files(folder):
    """Remove all LFS pointer files from the repository."""
    removed_files = []
    for root, dirs, files in os.walk(folder):
        # Skip .git directory
        if '.git' in root:
            continue
            
        for file in files:
            filepath = os.path.join(root, file)
            if is_lfs_pointer_file(filepath):
                os.remove(filepath)
                removed_files.append(filepath.replace(folder + os.sep, ''))
    
    return removed_files

# ========== Repository 분석 함수 (두 번째 코드에서) ========== #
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

# ========== Brave Search 헬퍼 (두 번째 코드에서) ========== #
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

# ========== AI 생성 헬퍼 (두 번째 코드에서) ========== #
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
                    {"role": "user", "content": f"Create a fully functional Gradio app for this repository:\n\n{context[:8000]}"}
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
                
                # JSON 파싱
                try:
                    if "```json" in response_text:
                        start = response_text.find("```json") + 7
                        end = response_text.find("```", start)
                        response_text = response_text[start:end].strip()
                    elif "```" in response_text:
                        start = response_text.find("```") + 3
                        end = response_text.find("```", start)
                        response_text = response_text[start:end].strip()
                    
                    result = json.loads(response_text)
                    
                    if not all(key in result for key in ["app_py", "requirements_txt", "summary"]):
                        raise ValueError("Missing required keys in response")
                    
                    if "gradio" not in result.get("requirements_txt", "").lower():
                        result["requirements_txt"] = "gradio>=5.35.0\n" + result.get("requirements_txt", "")
                    
                    return result
                    
                except (json.JSONDecodeError, ValueError) as e:
                    print(f"⚠️ JSON 파싱 오류: {e}")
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
    
    # 의존성 기반 앱 타입 결정
    deps = " ".join(analysis.get("dependencies", [])) if analysis else ""
    has_ml = any(lib in deps for lib in ["torch", "tensorflow", "transformers", "scikit-learn"])
    has_cv = any(lib in deps for lib in ["cv2", "PIL", "pillow", "opencv"])
    has_nlp = any(lib in deps for lib in ["transformers", "nltk", "spacy"])
    has_audio = any(lib in deps for lib in ["librosa", "soundfile", "pyaudio"])
    
    # 기본 requirements
    requirements = ["gradio>=5.35.0"]
    if analysis and analysis.get("dependencies"):
        # 주요 의존성만 필터링
        filtered_deps = [dep for dep in analysis["dependencies"][:15] 
                        if not dep.startswith("git+") and not dep.startswith("-e")]
        requirements.extend(filtered_deps)
    
    # 앱 타입별 템플릿 생성
    if has_cv:
        app_code = f'''import gradio as gr
from PIL import Image
import numpy as np

# Repository: {repo_url}
# {description}

def process_image(image):
    """이미지 처리 함수 - 실제 구현으로 교체 필요"""
    if image is None:
        return None, "Please upload an image"
    
    # 여기에 실제 이미지 처리 로직 구현
    # 예: 모델 로드, 전처리, 추론, 후처리
    
    # 데모용 간단한 처리
    img_array = np.array(image)
    processed = Image.fromarray(img_array)
    
    info = f"Image shape: {img_array.shape}"
    return processed, info

# Gradio 인터페이스 생성
with gr.Blocks(title="{repo_name}") as demo:
    gr.Markdown(f"""
    # {repo_name.replace("-", " ").title()}
    
    {description}
    
    This space was created from: [{repo_url}]({repo_url})
    """)
    
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(label="Input Image", type="pil")
            process_btn = gr.Button("Process Image", variant="primary")
        
        with gr.Column():
            output_image = gr.Image(label="Output Image")
            output_info = gr.Textbox(label="Information")
    
    process_btn.click(
        fn=process_image,
        inputs=input_image,
        outputs=[output_image, output_info]
    )

if __name__ == "__main__":
    demo.launch()
'''
    
    elif has_nlp:
        app_code = f'''import gradio as gr

# Repository: {repo_url}
# {description}

def process_text(text, max_length=100):
    """텍스트 처리 함수 - 실제 구현으로 교체 필요"""
    if not text:
        return "Please enter some text"
    
    # 여기에 실제 NLP 처리 로직 구현
    
    # 데모용 간단한 처리
    word_count = len(text.split())
    char_count = len(text)
    
    result = f"""
    **Analysis Results:**
    - Word count: {word_count}
    - Character count: {char_count}
    - Average word length: {char_count/max(word_count, 1):.1f}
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
    
    process_btn.click(
        fn=process_text,
        inputs=[input_text, max_length],
        outputs=output_text
    )

if __name__ == "__main__":
    demo.launch()
'''
    
    else:
        app_code = f'''import gradio as gr

# Repository: {repo_url}
# {description}

def main_function(input_data):
    """메인 처리 함수 - 실제 구현으로 교체 필요"""
    if not input_data:
        return "Please provide input"
    
    # 여기에 실제 처리 로직 구현
    
    result = f"Processed successfully! Input received: {input_data}"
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
            input_data = gr.Textbox(
                label="Input",
                placeholder="Enter your input here...",
                lines=3
            )
            process_btn = gr.Button("Process", variant="primary")
        
        with gr.Column():
            output_data = gr.Textbox(label="Output")
    
    process_btn.click(
        fn=main_function,
        inputs=input_data,
        outputs=output_data
    )

if __name__ == "__main__":
    demo.launch()
'''
    
    return {
        "app_py": app_code,
        "requirements_txt": "\n".join(requirements),
        "summary": f"Smart template created for {repo_name}"
    }

# ========== 통합된 메인 clone 함수 ========== #
def clone(profile: gr.OAuthProfile, oauth_token: gr.OAuthToken, repo_git, repo_hf, sdk_type, skip_lfs, enable_smart_generation):
    """GitHub 레포지토리를 HuggingFace Space로 복제하고 스마트하게 app.py 생성"""
    folder = str(uuid.uuid4())
    
    try:
        # Initialize progress messages
        yield "🔄 Starting clone process..."
        
        # Clone the repository
        yield f"📥 Cloning repository from {repo_git}..."
        
        env = os.environ.copy()
        
        # Always skip LFS download initially to avoid errors
        env['GIT_LFS_SKIP_SMUDGE'] = '1'
        clone_cmd = ['git', 'clone', '--recurse-submodules', repo_git, folder]
        subprocess.run(clone_cmd, check=True, env=env)
        
        if not skip_lfs:
            # Try to pull LFS files
            yield "📦 Attempting to download LFS files..."
            try:
                subprocess.run(['git', 'lfs', 'install'], cwd=folder, check=True)
                lfs_result = subprocess.run(['git', 'lfs', 'pull'], cwd=folder, capture_output=True, text=True)
                
                if lfs_result.returncode != 0:
                    yield f"⚠️ Warning: LFS download failed: {lfs_result.stderr}"
                    yield "⚠️ Will remove LFS pointer files to prevent upload errors..."
                    skip_lfs = True  # Force LFS skip
                else:
                    yield "✅ LFS files downloaded successfully"
            except Exception as e:
                yield f"⚠️ LFS error: {str(e)}"
                yield "⚠️ Will remove LFS pointer files to prevent upload errors..."
                skip_lfs = True  # Force LFS skip
        
        # If we're skipping LFS, remove all LFS pointer files
        if skip_lfs:
            yield "🧹 Removing LFS pointer files..."
            removed_files = remove_lfs_files(folder)
            if removed_files:
                yield f"📝 Removed {len(removed_files)} LFS pointer files"
                # Show first few removed files
                for file in removed_files[:5]:
                    yield f"  - {file}"
                if len(removed_files) > 5:
                    yield f"  ... and {len(removed_files) - 5} more files"
        
        # 스마트 생성이 활성화된 경우
        if enable_smart_generation:
            yield "🔍 Analyzing repository structure..."
            folder_path = Path(folder)
            analysis = analyze_repository(folder_path)
            
            yield "🔍 Searching for additional information..."
            search_info = search_repo_info(repo_git)
            
            yield "🤖 Generating smart Gradio app..."
            generated = generate_gradio_app(repo_git, analysis, search_info)
            
            if generated and isinstance(generated, dict) and "app_py" in generated:
                # app.py 생성/덮어쓰기
                app_path = folder_path / "app.py"
                app_path.write_text(generated["app_py"], encoding="utf-8")
                yield "✅ Smart app.py generated"
                
                # requirements.txt 업데이트
                req_path = folder_path / "requirements.txt"
                existing_reqs = set()
                if req_path.exists():
                    existing_reqs = set(req_path.read_text(encoding="utf-8").strip().split("\n"))
                
                new_reqs = set(generated["requirements_txt"].strip().split("\n"))
                all_reqs = existing_reqs.union(new_reqs)
                
                # gradio 버전 확인
                gradio_reqs = [r for r in all_reqs if r.startswith("gradio")]
                if gradio_reqs:
                    all_reqs = {r for r in all_reqs if not r.startswith("gradio")}
                    all_reqs.add("gradio>=5.35.0")
                else:
                    all_reqs.add("gradio>=5.35.0")
                
                req_path.write_text("\n".join(sorted(all_reqs)), encoding="utf-8")
                yield "✅ Requirements.txt updated"
                
                # README.md 업데이트
                readme_path = folder_path / "README.md"
                if not readme_path.exists():
                    readme_content = f"""---
title: {repo_hf.replace("-", " ").title()}
emoji: 🚀
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: "5.35.0"
app_file: app.py
pinned: false
---

# {repo_hf.replace("-", " ").title()}

{analysis.get('description', 'Deployed from GitHub repository')}

Deployed from: {repo_git}

## Features
This Space provides a Gradio interface for the repository's main functionality.
The app.py was automatically generated based on repository analysis.

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference
"""
                    readme_path.write_text(readme_content, encoding="utf-8")
                    yield "✅ README.md created"
        
        # Also clean up .gitattributes to remove LFS tracking
        gitattributes_path = os.path.join(folder, '.gitattributes')
        if os.path.exists(gitattributes_path):
            yield "🧹 Cleaning .gitattributes file..."
            with open(gitattributes_path, 'r') as f:
                lines = f.readlines()
            
            new_lines = []
            for line in lines:
                if 'filter=lfs' not in line:
                    new_lines.append(line)
            
            if new_lines:
                with open(gitattributes_path, 'w') as f:
                    f.writelines(new_lines)
            else:
                # Remove empty .gitattributes
                os.remove(gitattributes_path)
        
        # Remove .git directory to save space and avoid issues
        git_dir = os.path.join(folder, '.git')
        if os.path.exists(git_dir):
            shutil.rmtree(git_dir)
            yield "🧹 Removed .git directory"
        
        # Create the HuggingFace repo
        yield "🏗️ Creating Hugging Face Space..."
        api = HfApi(token=oauth_token.token)
        
        repo_id = f"{profile.username}/{slugify(repo_hf)}"
        
        try:
            api.create_repo(
                repo_id,
                repo_type="space",
                space_sdk=sdk_type,
                exist_ok=True
            )
        except Exception as e:
            yield f"⚠️ Warning creating repo: {str(e)}. Attempting to continue..."
        
        # Check folder size
        folder_size = sum(os.path.getsize(os.path.join(dirpath, filename)) 
                         for dirpath, dirnames, filenames in os.walk(folder) 
                         for filename in filenames) / (1024 * 1024)  # Size in MB
        
        yield f"📊 Folder size: {folder_size:.2f} MB"
        
        # Count remaining files
        file_count = sum(len(files) for _, _, files in os.walk(folder))
        yield f"📁 Total files to upload: {file_count}"
        
        # Upload to HuggingFace
        try:
            if folder_size > 500:  # If larger than 500MB, use upload_large_folder
                yield "📤 Uploading large folder to Hugging Face (this may take several minutes)..."
                api.upload_large_folder(
                    folder_path=folder,
                    repo_id=repo_id,
                    repo_type="space",
                    allow_patterns=None,
                    ignore_patterns=None
                )
            else:
                yield "📤 Uploading to Hugging Face..."
                api.upload_folder(
                    folder_path=folder,
                    repo_id=repo_id,
                    repo_type="space",
                    allow_patterns=None,
                    ignore_patterns=None
                )
        except Exception as upload_error:
            # If upload fails, try to give more specific error info
            error_msg = str(upload_error)
            if "LFS pointer" in error_msg:
                yield "❌ Upload failed due to remaining LFS pointer files"
                yield "🔍 Searching for remaining LFS pointers..."
                
                # Do another scan for LFS files
                for root, dirs, files in os.walk(folder):
                    for file in files:
                        filepath = os.path.join(root, file)
                        if is_lfs_pointer_file(filepath):
                            yield f"  Found LFS pointer: {filepath.replace(folder + os.sep, '')}"
            raise upload_error
        
        # Clean up the temporary folder
        shutil.rmtree(folder)
        
        space_url = f"https://huggingface.co/spaces/{repo_id}"
        yield f"✅ Successfully created: {space_url}"
        
        if skip_lfs:
            yield "⚠️ Note: LFS files were removed. The Space may be missing some large files (videos, models, etc.)"
        
        if enable_smart_generation:
            yield "🤖 Smart app.py was generated based on repository analysis"
    
    except subprocess.CalledProcessError as e:
        if os.path.exists(folder):
            shutil.rmtree(folder)
        yield f"❌ Git error: {str(e)}"
    except Exception as e:
        if os.path.exists(folder):
            shutil.rmtree(folder)
        yield f"❌ Error: {str(e)}"

# Custom CSS for better styling
css = """
.container {
    max-width: 900px;
    margin: auto;
    padding: 20px;
}
.output-box {
    min-height: 100px;
    max-height: 400px;
    overflow-y: auto;
    font-family: monospace;
    font-size: 14px;
    line-height: 1.5;
}
.warning-box {
    background-color: #fff3cd;
    border: 1px solid #ffeaa7;
    border-radius: 4px;
    padding: 12px;
    margin: 10px 0;
}
.error-box {
    background-color: #f8d7da;
    border: 1px solid #f5c6cb;
    border-radius: 4px;
    padding: 12px;
    margin: 10px 0;
}
.info-box {
    background-color: #d1ecf1;
    border: 1px solid #bee5eb;
    border-radius: 4px;
    padding: 12px;
    margin: 10px 0;
}
"""

with gr.Blocks(css=css) as demo:
    gr.Markdown("# 🚀 Smart GitHub to Hugging Face Space Cloner")
    gr.Markdown("""
    Clone any public GitHub repository and convert it to a Hugging Face Space!
    
    **Features:**
    - ✅ Automatic handling of Git LFS issues
    - ✅ Removes problematic LFS pointer files
    - ✅ Progress updates during cloning
    - ✅ Support for large repositories
    - 🤖 **NEW: Smart app.py generation with AI analysis**
    """)
    
    gr.LoginButton()
    
    with gr.Row():
        with gr.Column():
            repo_git = gr.Textbox(
                label="GitHub Repository URL",
                placeholder="https://github.com/username/repository",
                info="Enter the full URL of the GitHub repository"
            )
            repo_hf = gr.Textbox(
                label="Hugging Face Space Name",
                placeholder="my-awesome-space",
                info="Choose a name for your new Space (will be slugified)"
            )
            sdk_choices = gr.Radio(
                ["gradio", "streamlit", "docker", "static"],
                label="Space SDK",
                value="gradio",
                info="Select the SDK type for your Space"
            )
            skip_lfs = gr.Checkbox(
                label="Skip Git LFS files",
                value=True,  # Default to True due to common LFS issues
                info="Recommended if the repo has large files (videos, models, datasets)"
            )
            enable_smart_generation = gr.Checkbox(
                label="🤖 Enable Smart app.py Generation (Beta)",
                value=False,
                info="Analyze repository and generate working Gradio interface with AI"
            )
            
            gr.Markdown("""
            <div class="warning-box">
            <strong>⚠️ About Git LFS</strong><br>
            Many repos use Git LFS for large files. If these files are missing or causing errors, 
            keeping "Skip Git LFS files" checked will remove them and allow successful cloning.
            </div>
            """)
            
            # Smart Generation 정보
            gr.Markdown("""
            <div class="info-box">
            <strong>🤖 About Smart Generation</strong><br>
            When enabled, the system will:
            <ul>
                <li>Analyze repository structure and dependencies</li>
                <li>Search for usage examples and documentation</li>
                <li>Generate a working Gradio interface using AI</li>
                <li>Create appropriate requirements.txt</li>
            </ul>
            <br>
            <strong>Required Environment Variables:</strong><br>
            - <code>OPENAI_API_KEY</code> or <code>FRIENDLI_TOKEN</code> for AI generation<br>
            - <code>BAPI_TOKEN</code> for web search (optional)
            </div>
            """)
            
            btn = gr.Button("🎯 Clone Repository", variant="primary")
            
        with gr.Column():
            output = gr.Textbox(
                label="Progress",
                lines=15,
                elem_classes=["output-box"],
                interactive=False,
                show_copy_button=True
            )
    
    gr.Markdown("""
    ### 📝 Instructions:
    1. **Login**: Click the login button to authenticate with Hugging Face
    2. **Repository URL**: Enter the full GitHub repository URL
    3. **Space Name**: Choose a name for your new Space
    4. **SDK**: Select the appropriate SDK for your Space
    5. **LFS Files**: Keep "Skip Git LFS files" checked if unsure
    6. **Smart Generation**: Enable to automatically create working app.py
    7. **Clone**: Click "Clone Repository" and monitor progress
    
    ### 🚨 Troubleshooting:
    
    <div class="error-box">
    <strong>LFS pointer file errors?</strong><br>
    Make sure "Skip Git LFS files" is checked. This removes large file pointers that can cause upload failures.
    </div>
    
    - **Missing files after cloning**: The repository used Git LFS for large files that are no longer available
    - **Slow uploads**: Large repositories take time. Consider using a smaller repository or removing unnecessary files
    - **Space doesn't work**: Check if removed LFS files were essential (models, data, etc.) and add them manually
    - **Smart Generation issues**: Make sure you have the required API keys set in environment variables
    """)
    
    btn.click(
        fn=clone,
        inputs=[repo_git, repo_hf, sdk_choices, skip_lfs, enable_smart_generation],
        outputs=output
    )

if __name__ == "__main__":
    demo.launch()