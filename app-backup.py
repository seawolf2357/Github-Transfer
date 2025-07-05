#!/usr/bin/env python3
"""
HF Space Auto-Deployer - README 오류 수정 버전
----------------------------------------
공개 Git 레포지토리를 Hugging Face Gradio Space로 자동 변환 및 배포합니다.
Git 명령어를 사용하지 않고 HuggingFace API만 사용하는 안정적인 버전입니다.

필요 환경변수:
- HF_TOKEN: HuggingFace Write Token (선택, UI에서 입력 가능)
- BAPI_TOKEN: Brave Search API Key (선택)
- OPENAI_API_KEY 또는 FRIENDLI_TOKEN: AI 생성용 (선택)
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
from pathlib import Path
from typing import Optional, Dict, List

import gradio as gr
from huggingface_hub import HfApi, create_repo

# ========== Brave Search 헬퍼 (선택적) ========== #
def brave_search_repo(repo_url: str, count: int = 5) -> List[Dict]:
    """Brave Search API로 레포지토리 메타데이터 수집"""
    api_key = os.getenv("BAPI_TOKEN")
    if not api_key:
        print("⚠️ BAPI_TOKEN이 설정되지 않아 검색을 건너뜁니다.")
        return []
    
    # API 키 정리 (줄바꿈, 공백 제거)
    api_key = api_key.strip()
    
    headers = {"X-Subscription-Token": api_key, "Accept": "application/json"}
    params = {"q": f'site:github.com "{repo_url}"', "count": count, "search_lang": "en"}
    
    try:
        resp = requests.get(
            "https://api.search.brave.com/res/v1/web/search",
            headers=headers, 
            params=params, 
            timeout=10
        )
        resp.raise_for_status()
        return resp.json().get("web", {}).get("results", [])
    except Exception as e:
        print(f"⚠️ Brave Search 경고: {e}")
        return []

# ========== AI 생성 헬퍼 (선택적) ========== #
def generate_gradio_app(context: str) -> Dict:
    """AI로 Gradio 앱 생성 또는 기본 템플릿 반환"""
    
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
                    {
                        "role": "system",
                        "content": "You are an expert at creating Gradio apps. Generate a complete, working Gradio app based on the repository context. Return only valid JSON with keys: app_py, requirements_txt, summary. IMPORTANT: Always use gradio>=5.35.0 in requirements_txt."
                    },
                    {"role": "user", "content": f"Create a Gradio app for:\n{context[:4000]}"}
                ],
                "temperature": 0.7,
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
                print("✅ OpenAI API로 앱 생성 성공")
                
                # JSON 파싱
                if "```json" in response_text:
                    start = response_text.find("```json") + 7
                    end = response_text.find("```", start)
                    response_text = response_text[start:end].strip()
                
                return json.loads(response_text)
        except Exception as e:
            print(f"⚠️ OpenAI API 오류: {e}")
    
    # Friendli 시도
    friendli_token = os.getenv("FRIENDLI_TOKEN")
    if friendli_token:
        try:
            for endpoint in [
                "https://api.friendli.ai/v1/chat/completions",
                "https://api.friendli.ai/dedicated/v1/chat/completions"
            ]:
                headers = {
                    "Authorization": f"Bearer {friendli_token.strip()}",
                    "Content-Type": "application/json"
                }
                
                payload = {
                    "model": "meta-llama-3.1-70b-instruct",
                    "messages": [
                        {
                            "role": "system",
                            "content": "Generate a Gradio app. Return JSON with keys: app_py, requirements_txt, summary. IMPORTANT: Always use gradio>=5.35.0 in requirements_txt."
                        },
                        {"role": "user", "content": f"Create Gradio app for:\n{context[:4000]}"}
                    ],
                    "max_tokens": 4000,
                    "temperature": 0.7
                }
                
                r = requests.post(endpoint, json=payload, headers=headers, timeout=30)
                if r.status_code == 200:
                    response_text = r.json()["choices"][0]["message"]["content"]
                    print(f"✅ Friendli API로 앱 생성 성공")
                    
                    if "```json" in response_text:
                        start = response_text.find("```json") + 7
                        end = response_text.find("```", start)
                        response_text = response_text[start:end].strip()
                    
                    return json.loads(response_text)
        except Exception as e:
            print(f"⚠️ Friendli API 오류: {e}")
    
    # 기본 템플릿 반환
    print("ℹ️ AI API가 없어 기본 템플릿을 사용합니다.")
    return None

# ========== 메인 배포 함수 ========== #
def deploy(repo_url: str, hf_token: str, private: bool = False) -> str:
    """레포지토리를 Gradio Space로 배포 (저장소 내용 그대로 복사)"""
    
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
    repo_name = repo_name.replace(".", "-").replace("_", "-")[:32]  # 32자 제한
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
            # LFS 파일을 포함하여 클론
            git.Repo.clone_from(repo_url, src_path, depth=1)
            print("✅ 레포지토리 클론 완료")
            
            # Git LFS 파일 체크 및 다운로드 시도
            try:
                repo = git.Repo(src_path)
                # LFS 파일 다운로드 시도
                repo.git.lfs('pull')
                print("✅ LFS 파일 다운로드 시도")
            except Exception as lfs_error:
                print(f"⚠️ LFS 파일 다운로드 건너뜀: {lfs_error}")
                
        except Exception as e:
            print(f"❌ 레포 클론 실패: {e}")
            raise
        
        # Space에 업로드할 파일들 준비
        print("\n🔍 레포지토리 파일 분석 중...")
        
        # 기본 Gradio app.py가 있는지 확인
        has_app_py = (src_path / "app.py").exists()
        has_gradio_app = False
        
        # Gradio 관련 파일 찾기
        gradio_files = []
        for pattern in ["*gradio*.py", "*demo*.py", "*interface*.py", "*ui*.py"]:
            gradio_files.extend(src_path.glob(pattern))
        
        # requirements.txt 확인
        has_requirements = (src_path / "requirements.txt").exists()
        requirements_content = ""
        
        if has_requirements:
            requirements_content = (src_path / "requirements.txt").read_text(encoding="utf-8")
            # Gradio 버전 확인 및 업데이트
            if "gradio" not in requirements_content.lower():
                requirements_content += "\ngradio>=5.35.0"
            else:
                # 기존 gradio 버전을 5.35.0으로 업데이트
                import re
                requirements_content = re.sub(
                    r'gradio[>=<~=]*[\d.]*',
                    'gradio>=5.35.0',
                    requirements_content,
                    flags=re.IGNORECASE
                )
        else:
            # requirements.txt가 없으면 기본 생성
            requirements_content = "gradio>=5.35.0\n"
        
        # README.md 생성 (YAML 헤더를 정확하게 생성)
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

Deployed from: {repo_url}

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference
"""
        
        # 파일 업로드
        print("\n📤 Space에 파일 업로드 중...")
        
        # 업로드할 파일 목록 생성 (모든 파일 복사)
        files_to_upload = []
        
        # .git 폴더를 제외한 모든 파일 복사
        for file_path in src_path.rglob("*"):
            if file_path.is_file() and ".git" not in str(file_path):
                relative_path = file_path.relative_to(src_path)
                
                # README.md는 건너뛰기 (나중에 새로 생성)
                if str(relative_path).lower() == "readme.md":
                    continue
                
                # LFS 포인터 파일 체크
                is_lfs_pointer = False
                try:
                    with open(file_path, 'rb') as f:
                        header = f.read(100)
                        if header.startswith(b'version https://git-lfs.github.com/spec/'):
                            is_lfs_pointer = True
                            print(f"  ⚠️ LFS 파일 건너뜀: {relative_path}")
                except:
                    pass
                
                if is_lfs_pointer:
                    continue
                
                # 대용량 파일 필터링 (100MB 이상)
                try:
                    file_size = file_path.stat().st_size
                    if file_size > 100 * 1024 * 1024:
                        print(f"  ⚠️ 큰 파일 건너뜀: {relative_path} ({file_size / 1024 / 1024:.1f}MB)")
                        continue
                except:
                    continue
                
                # 특정 확장자 필터링 (대용량 미디어 파일)
                skip_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv',
                                 '.zip', '.tar', '.gz', '.rar', '.7z',
                                 '.weights', '.pkl', '.pth', '.h5', '.ckpt'}
                if file_path.suffix.lower() in skip_extensions:
                    print(f"  ⚠️ 미디어/아카이브 파일 건너뜀: {relative_path}")
                    continue
                
                files_to_upload.append((str(relative_path), file_path))
        
        # app.py가 없고 Gradio 파일도 없으면 기본 app.py 생성
        if not has_app_py and not gradio_files:
            print("  ⚠️ app.py가 없어 기본 템플릿 생성")
            app_content = f'''import gradio as gr

def main():
    return f"""
    # {repo_name.replace("-", " ").title()}
    
    This Space was deployed from: {repo_url}
    
    The original repository doesn't contain a Gradio app.
    Please create an app.py file with your Gradio interface.
    
    ## Repository Structure
    Check the Files tab to see all uploaded files from the repository.
    """

demo = gr.Interface(
    fn=main,
    inputs=None,
    outputs="markdown",
    title=f"{repo_name.replace("-", " ").title()} - Deployed from GitHub",
    description="Please edit app.py to add your Gradio interface."
)

if __name__ == "__main__":
    demo.launch()
'''
            # app.py를 파일 목록 맨 앞에 추가
            files_to_upload.insert(0, ("app.py", app_content))
        
        # requirements.txt 업데이트
        files_to_upload.insert(0, ("requirements.txt", requirements_content))
        
        # README.md를 맨 앞에 추가 (항상 새로 생성)
        files_to_upload.insert(0, ("README.md", readme_content))
        
        # 모든 파일을 한 번에 업로드 (rate limit 회피)
        print("\n📤 파일 준비 중...")
        
        # 임시 디렉토리 생성
        upload_dir = work_path / "upload"
        upload_dir.mkdir(exist_ok=True)
        
        # 파일 준비
        for file_info in files_to_upload:
            try:
                if isinstance(file_info[1], str):
                    # 문자열 컨텐츠
                    path_in_repo = file_info[0]
                    content = file_info[1]
                    
                    # 디렉토리 생성
                    file_path = upload_dir / path_in_repo
                    file_path.parent.mkdir(parents=True, exist_ok=True)
                    
                    # 파일 쓰기
                    file_path.write_text(content, encoding="utf-8")
                else:
                    # 파일 복사
                    path_in_repo = file_info[0]
                    src_file = file_info[1]
                    
                    # 디렉토리 생성
                    dst_file = upload_dir / path_in_repo
                    dst_file.parent.mkdir(parents=True, exist_ok=True)
                    
                    # 파일 복사
                    shutil.copy2(src_file, dst_file)
                    
            except Exception as e:
                print(f"  ⚠️ {path_in_repo} 준비 실패: {e}")
                continue
        
        # 한 번에 모든 파일 업로드
        try:
            print("\n📤 Space에 파일 업로드 중...")
            api.upload_folder(
                folder_path=upload_dir,
                repo_id=space_id,
                repo_type="space",
                commit_message="Initial deployment from GitHub repository",
                ignore_patterns=["*.pyc", "__pycache__", ".git*", ".DS_Store"]
            )
            print(f"\n✅ 모든 파일 업로드 완료!")
        except Exception as e:
            if "429" in str(e):
                print(f"\n⚠️ Rate limit 오류: {e}")
                print("\n💡 해결 방법:")
                print("1. 1시간 후에 다시 시도하세요")
                print("2. 또는 수동으로 Space를 생성하고 파일을 업로드하세요")
                print(f"   - Space URL: https://huggingface.co/spaces/{space_id}")
                raise RuntimeError("Rate limit에 걸렸습니다. 1시간 후 다시 시도해주세요.")
            else:
                raise
        

    
    return f"https://huggingface.co/spaces/{space_id}"

# ========== Gradio UI ========== #
def launch_deploy(repo_url: str, private: bool, profile: gr.OAuthProfile | None) -> str:
    """Gradio UI에서 호출되는 배포 함수"""
    
    # 토큰 가져오기
    hf_token = None
    
    # OAuth 프로필 확인
    if profile and hasattr(profile, 'token'):
        hf_token = profile.token
        if hf_token:
            hf_token = hf_token.strip()
    
    # 환경변수 폴백
    if not hf_token:
        hf_token = os.environ.get("HF_TOKEN")
        if hf_token:
            hf_token = hf_token.strip()
    
    if not hf_token:
        return """### ❌ 인증 필요

HuggingFace 토큰이 필요합니다. 다음 중 하나의 방법을 사용하세요:

1. **환경변수 설정** (권장)
   - Space Settings → Variables and secrets
   - `HF_TOKEN` = `hf_xxxxx...` 추가
   - Space 재시작

2. **OAuth 로그인** (OAuth 설정 필요)
   - README.md에 `hf_oauth: true` 추가
   - 우측 상단에서 로그인

**토큰 생성**: https://huggingface.co/settings/tokens (Write 권한 필요)"""
    
    # URL 검증
    repo_url = repo_url.strip()
    if not repo_url:
        return "### ❌ Repository URL을 입력해주세요."
    
    if not repo_url.startswith(("https://github.com/", "http://github.com/")):
        return """### ❌ 잘못된 URL 형식

GitHub URL 형식으로 입력해주세요.
예: `https://github.com/username/repository`"""
    
    # 배포 실행
    try:
        space_url = deploy(repo_url, hf_token, private)
        
        return f"""### ✅ Space 배포 완료! 🎉

**Space URL**: [{space_url}]({space_url})

**다음 단계:**
1. 위 링크를 클릭하여 Space 방문
2. 2-3분 정도 빌드 대기
3. Files 탭에서 `app.py` 편집하여 기능 추가

**Tips:**
- 빌드 상태는 Logs 탭에서 확인
- 오류가 있다면 Files → app.py에서 수정
- requirements.txt에 필요한 패키지 추가"""
        
    except Exception as e:
        error_msg = str(e)
        
        if "인증 실패" in error_msg or "401" in error_msg:
            return """### ❌ 인증 실패

토큰이 유효하지 않거나 권한이 부족합니다.

**해결 방법:**
1. [토큰 생성 페이지](https://huggingface.co/settings/tokens) 방문
2. New token → **write** 권한 체크
3. Space Settings에서 HF_TOKEN 업데이트"""
        
        elif "already exists" in error_msg:
            return """### ⚠️ Space가 이미 존재합니다

동일한 이름의 Space가 이미 있습니다.
- 기존 Space를 삭제하거나
- 다른 Repository를 선택하세요"""
        
        elif "LFS pointer pointed to a file that does not exist" in error_msg:
            return """### ⚠️ LFS 파일 오류

저장소에 Git LFS로 관리되는 대용량 파일이 있지만 실제 파일이 없습니다.

**해결 방법:**

1. **자동 해결됨**: 
   - LFS 파일들을 자동으로 제외하고 다시 시도하세요
   - 비디오, 모델 파일 등은 건너뜁니다

2. **수동으로 필요한 파일만 업로드**:
   - Space를 수동으로 생성
   - 필요한 코드 파일만 선택적으로 업로드

3. **원본 저장소에서 LFS 파일 다운로드**:
   ```bash
   git clone <repo-url>
   cd <repo-name>
   git lfs pull
   ```

**참고**: Gradio 앱 실행에 필수적이지 않은 미디어 파일들은 제외해도 됩니다."""
        
        elif "429" in error_msg or "rate-limited" in error_msg.lower() or "Rate limit" in error_msg:
            # Space 이름 생성
            repo_name = Path(repo_url.rstrip("/")).name.lower()
            repo_name = repo_name.replace(".", "-").replace("_", "-")[:32]
            
            # 사용자 이름 가져오기
            try:
                api = HfApi(token=hf_token)
                user_info = api.whoami()
                user = user_info["name"]
                space_id = f"{user}/{repo_name}-space"
                space_url = f"https://huggingface.co/spaces/{space_id}"
            except:
                space_url = "https://huggingface.co/new-space"
            
            return f"""### ⚠️ Rate Limit 초과

HuggingFace API 사용 한도를 초과했습니다.

**🚀 대체 방법 - 수동 배포:**

1. **Space 생성하기**
   - [새 Space 만들기]({space_url}) 클릭
   - Space 이름: `{repo_name}-space` (또는 원하는 이름)
   - SDK: **Gradio** 선택
   - Create Space 클릭

2. **파일 업로드하기**
   - Space의 **Files** 탭 클릭
   - **+ Add file** → **Upload files** 클릭
   - 아래 필수 파일들 업로드:

**📄 필수 파일 내용 (복사해서 사용):**

<details>
<summary><b>README.md</b> (클릭해서 펼치기)</summary>

```markdown
---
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

Deployed from: {repo_url}
```
</details>

<details>
<summary><b>app.py</b> (클릭해서 펼치기)</summary>

```python
import gradio as gr

def main():
    return f\"\"\"
    # Welcome to {repo_name.replace("-", " ").title()}
    
    This Space was created from: {repo_url}
    
    Please edit this app.py file to add your Gradio interface.
    \"\"\"

demo = gr.Interface(
    fn=main,
    inputs=None,
    outputs="markdown",
    title="{repo_name.replace("-", " ").title()}",
    description="Edit app.py to customize this Space"
)

if __name__ == "__main__":
    demo.launch()
```
</details>

<details>
<summary><b>requirements.txt</b> (클릭해서 펼치기)</summary>

```
gradio>=5.35.0
```
</details>

3. **GitHub 파일 복사** (선택사항)
   - GitHub repo의 파일들을 다운로드
   - Space에 드래그 앤 드롭으로 업로드

**⏰ 자동 배포 재시도:**
- 1시간 후에 다시 이 도구를 사용하세요
- 또는 내일 다시 시도하면 한도가 리셋됩니다

**💡 팁:** 
- 새 사용자는 처음에 제한이 있지만 시간이 지나면 한도가 증가합니다
- 한 번에 너무 많은 Space를 만들지 마세요"""
        
        else:
            return f"""### ❌ 배포 오류

**오류 내용:**
```
{error_msg}
```

**일반적인 해결 방법:**
1. Repository가 public인지 확인
2. 토큰이 올바른지 확인 (hf_로 시작)
3. 인터넷 연결 확인
4. 잠시 후 다시 시도"""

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
        .header h1 {
            margin: 0;
            font-size: 2.5em;
            font-weight: bold;
        }
        .header p {
            margin: 10px 0 0 0;
            font-size: 1.2em;
            opacity: 0.9;
        }
        .status-box {
            padding: 20px;
            border-radius: 10px;
            margin-top: 20px;
            background-color: #f8f9fa;
            border: 1px solid #dee2e6;
        }
        .info-box {
            background-color: #e3f2fd;
            padding: 15px 20px;
            border-radius: 8px;
            border-left: 4px solid #2196F3;
            margin: 15px 0;
        }
        .warning-box {
            background-color: #fff3cd;
            padding: 15px 20px;
            border-radius: 8px;
            border-left: 4px solid #ffc107;
            margin: 15px 0;
        }
        .gr-button-primary {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
            border: none !important;
            font-size: 1.1em !important;
            font-weight: bold !important;
            padding: 12px 30px !important;
            color: white !important;
        }
        .gr-button-primary:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }
        """
    ) as demo:
        with gr.Column(elem_classes="main-container"):
            # 헤더
            gr.HTML("""
            <div class="header">
                <h1>🚀 GitHub → HuggingFace Space</h1>
                <p>GitHub 저장소를 Gradio Space로 즉시 변환</p>
            </div>
            """)
            
            # 환경변수 상태 체크
            env_status = []
            if os.getenv("HF_TOKEN"):
                env_status.append("✅ HF_TOKEN 설정됨")
            else:
                env_status.append("⚠️ HF_TOKEN 미설정")
            
            if os.getenv("OPENAI_API_KEY"):
                env_status.append("✅ OpenAI API 사용 가능")
            elif os.getenv("FRIENDLI_TOKEN"):
                env_status.append("✅ Friendli API 사용 가능")
            else:
                env_status.append("ℹ️ AI API 미설정 (기본 템플릿 사용)")
            
            if os.getenv("BAPI_TOKEN"):
                env_status.append("✅ Brave Search 사용 가능")
            
            # 상태 표시
            status_html = "<div class='info-box'><b>🔧 환경 상태:</b><br>" + "<br>".join(env_status) + "</div>"
            gr.HTML(status_html)
            
            # OAuth 로그인 버튼 (OAuth 설정된 경우)
            if os.getenv("SPACE_ID"):  # Space 환경인 경우
                gr.LoginButton(value="Sign in with Hugging Face 🤗", size="lg")
            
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
                "🚀 Space 생성하기",
                variant="primary",
                size="lg"
            )
            
            # 결과 출력
            output_status = gr.Markdown(elem_classes="status-box")
            
            # 예시
            gr.Markdown("""
            ### 💡 예시 Repository
            - `https://github.com/gradio-app/gradio`
            - `https://github.com/huggingface/transformers`
            - `https://github.com/openai/whisper`
            """)
            
            # 사용 가이드
            with gr.Accordion("📚 사용 가이드", open=False):
                gr.Markdown("""
                ### 필수 설정
                1. **HF_TOKEN**: Space Settings → Variables and secrets에서 설정
                   - [토큰 생성](https://huggingface.co/settings/tokens) (write 권한 필요)
                
                ### 선택적 설정 (더 나은 결과를 위해)
                - **OPENAI_API_KEY**: GPT-4로 스마트한 앱 생성
                - **FRIENDLI_TOKEN**: Llama 3.1로 앱 생성
                - **BAPI_TOKEN**: 저장소 메타데이터 수집
                
                ### 작동 방식
                1. GitHub repository 분석
                2. AI가 맞춤형 Gradio 앱 생성 (AI 없으면 기본 템플릿)
                3. HuggingFace Space에 자동 배포
                4. 즉시 사용 가능!
                
                ### 문제 해결
                - **토큰 오류**: 토큰이 `hf_`로 시작하는지 확인
                - **빌드 실패**: Space Logs 확인
                - **수정 필요**: Files 탭에서 app.py 편집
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
    # CLI 인자 파싱
    parser = argparse.ArgumentParser(description="GitHub repo를 HF Space로 배포")
    parser.add_argument("--repo_url", help="GitHub repository URL")
    parser.add_argument("--hf_token", help="HuggingFace write token")
    parser.add_argument("--private", action="store_true", help="Create private Space")
    parser.add_argument("--no-ui", action="store_true", help="Run without UI")
    
    args = parser.parse_args()
    
    # CLI 모드
    if args.no_ui and args.repo_url and args.hf_token:
        try:
            url = deploy(args.repo_url, args.hf_token, args.private)
            print(f"\n✅ 배포 성공: {url}")
        except Exception as e:
            print(f"\n❌ 배포 실패: {e}", file=sys.stderr)
            sys.exit(1)
    
    # Gradio UI 모드
    else:
        print("\n" + "="*60)
        print("🚀 HF Space Auto-Deployer 시작")
        print("="*60)
        
        # 환경변수 상태 출력
        print("\n환경변수 상태:")
        print(f"  {'✅' if os.getenv('HF_TOKEN') else '❌'} HF_TOKEN")
        print(f"  {'✅' if os.getenv('OPENAI_API_KEY') else '⚠️'} OPENAI_API_KEY (선택)")
        print(f"  {'✅' if os.getenv('FRIENDLI_TOKEN') else '⚠️'} FRIENDLI_TOKEN (선택)")
        print(f"  {'✅' if os.getenv('BAPI_TOKEN') else '⚠️'} BAPI_TOKEN (선택)")
        
        print("\n" + "="*60 + "\n")
        
        # Gradio 앱 실행
        demo = create_ui()
        demo.launch(
            share=False,
            server_name="0.0.0.0",
            server_port=7860
        )

if __name__ == "__main__":
    main()