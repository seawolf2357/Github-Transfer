import gradio as gr
import os
import sys
from pathlib import Path

# repo_to_space_auto 모듈 동적 임포트
sys.path.insert(0, str(Path(__file__).parent))
from repo_to_space_auto import deploy

def launch_deploy(repo_url, private, request: gr.Request):
    """HF OAuth 토큰으로 Space 배포"""
    # OAuth로 받은 토큰 확인
    hf_token = request.headers.get("x-oauth-identity")
    
    if not hf_token:
        return """### ❌ 로그인 필요
        
상단의 'Sign in with Hugging Face' 버튼을 클릭해 로그인해주세요."""
    
    # 기존 환경변수 백업 및 임시 설정
    old_token = os.environ.get("HF_TOKEN")
    os.environ["HF_TOKEN"] = hf_token
    
    try:
        link = deploy(repo_url, hf_token, private=private)
        return f"""### ✅ Space 생성 완료

🎉 성공적으로 배포되었습니다!

**Space URL:** [{link}]({link})

---
*배포된 Space가 제대로 작동하는지 확인해보세요.*"""
    except Exception as e:
        return f"""### ❌ 배포 오류

오류 내용: `{str(e)}`

**가능한 원인:**
- 잘못된 Repository URL
- 권한 부족 (write 권한 필요)
- 네트워크 문제
- API 토큰 환경변수 미설정 (BAPI_TOKEN, FRIENDLI_TOKEN)"""
    finally:
        # 환경변수 복원
        if old_token:
            os.environ["HF_TOKEN"] = old_token
        elif "HF_TOKEN" in os.environ:
            del os.environ["HF_TOKEN"]

# Gradio 앱 구성
with gr.Blocks(
    title="HF Space Auto-Deployer",
    theme=gr.themes.Soft(),
    css="""
    .main-container { max-width: 800px; margin: 0 auto; }
    .gr-button-primary { background-color: #2563eb !important; }
    .status-box { padding: 20px; border-radius: 8px; margin-top: 20px; }
    """
) as demo:
    gr.Markdown("""
    # 🚀 Git Repository → Hugging Face Space 자동 배포
    
    공개 Git 저장소를 Hugging Face Gradio Space로 자동 변환하고 배포합니다.
    
    ## 사용 방법
    1. **Hugging Face 로그인** (상단 우측 버튼)
    2. Repository URL 입력
    3. Deploy 버튼 클릭
    
    ---
    """)
    
    with gr.Column(elem_classes="main-container"):
        # 로그인 상태 표시
        gr.LoginButton(
            value="Sign in with Hugging Face 🤗",
            variant="primary",
            size="lg"
        )
        
        gr.Markdown("### 📝 배포 설정")
        
        repo_input = gr.Textbox(
            label="Git Repository URL",
            placeholder="https://github.com/username/repository",
            info="공개 저장소 URL을 입력하세요"
        )
        
        private_checkbox = gr.Checkbox(
            label="🔒 Private Space로 생성",
            value=False,
            info="체크하면 비공개 Space로 생성됩니다"
        )
        
        deploy_btn = gr.Button(
            "🚀 Deploy to Space",
            variant="primary",
            size="lg"
        )
        
        output_status = gr.Markdown(
            elem_classes="status-box",
            visible=False
        )
        
        # 예시 및 도움말
        gr.Markdown("""
        ### 💡 예시
        - `https://github.com/gradio-app/gradio`
        - `https://github.com/huggingface/transformers`
        
        ### ⚠️ 주의사항
        - **환경변수 필요**: `BAPI_TOKEN` (Brave Search API), `FRIENDLI_TOKEN` (Friendli AI)
        - Space 이름은 repository 이름을 기반으로 자동 생성됩니다
        - GPU가 필요한 경우 Space 생성 후 수동 설정이 필요합니다
        """)
    
    # 이벤트 핸들러
    deploy_btn.click(
        fn=launch_deploy,
        inputs=[repo_input, private_checkbox],
        outputs=output_status
    ).then(
        fn=lambda: gr.update(visible=True),
        outputs=output_status
    )

if __name__ == "__main__":
    demo.launch(
        ssr_mode=False,  # SSR 비활성화로 경고 제거
        show_error=True
    )