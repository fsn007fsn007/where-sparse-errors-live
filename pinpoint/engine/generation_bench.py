NO_THINK = "<think></think>"


def render(tok, prompt, think):
    msgs = [{"role": "user", "content": prompt}]
    if think:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tok.apply_chat_template(msgs + [{"role": "assistant", "content": NO_THINK}], tokenize=False,
                                   continue_final_message=True, enable_thinking=False)
