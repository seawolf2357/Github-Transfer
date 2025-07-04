import gradio as gr
import os
from repo_to_space_auto import deploy   # 같은 디렉터리에 파일이 있을 때 import 가능

def launch(repo_url, hf_token, private):
    # 환경변수 토큰 자동 주입(선택 사항)
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    try:
        link = deploy(repo_url, hf_token, private=private)
        return f"### ✅ Space 생성 완료\n\n[{link}]({link})"
    except Exception as e:
        return f"### ❌ 오류: {e}"

with gr.Blocks(title="HF Space Auto-Deployer") as demo:
    gr.Markdown("## 🔄 Git 레포 → Hugging Face Gradio Space 자동 배포")
    repo_in   = gr.Textbox(label="Repository URL")
    token_in  = gr.Textbox(label="HF Write Token", type="password")
    priv_in   = gr.Checkbox(label="Private Space", value=False)
    out_md    = gr.Markdown()
    gr.Button("Deploy").click(fn=launch, inputs=[repo_in, token_in, priv_in], outputs=out_md)

if __name__ == "__main__":
    demo.launch()
