# guided-learning — skill portátil do método LearnHarness

O mesmo fluxo do plugin (`probe → plan em DAG Mermaid → um passo por vez com predict/check`, resposta pré-comprometida, voz sem elogios, grafo de proposições), sem depender do Hermes.

| Arquivo | Para quê |
|---|---|
| `SKILL.md` | O skill, no formato aberto Agent Skills (frontmatter `name` + `description`). Fonte única do método. |
| `scripts/lesson.py` | Só Python padrão. Guarda o checkpoint e recusa movimentos fora de ordem, como os hooks do plugin. Usado no modo agente. |
| `PROMPT.md` | Gerado a partir do `SKILL.md`, sem a parte do script (~5,3 mil caracteres). Para chats sem ferramentas. |

## Onde instalar

Os caminhos de pastas mudam entre versões; confira a documentação do produto que você usa.

**Agentes com shell (modo agente, com o script):**
- **Claude Code:** copie a pasta para `~/.claude/skills/guided-learning/` (todos os projetos) ou `.claude/skills/guided-learning/` (um repositório).
- **OpenAI Codex CLI** e **Gemini CLI:** ambos leem skills no formato `SKILL.md`; copie a pasta para o diretório de skills da ferramenta. Se a sua versão não suportar skills, aponte para o `SKILL.md` no `AGENTS.md` / `GEMINI.md` do projeto.
- **Hermes:** use o plugin deste repositório; ele tem enforcement mais forte (hooks).

**Chats (modo chat, sem script):**
- **claude.ai:** compacte a pasta em zip e envie em Configurações → Capacidades → Skills, ou cole o `PROMPT.md` nas instruções de um Projeto.
- **ChatGPT:** cole o `PROMPT.md` nas instruções de um GPT personalizado ou de um Projeto.
- **Gemini:** cole o `PROMPT.md` nas instruções de um Gem.

## Trocar de provedor no meio da lição

Os dois modos usam o mesmo bloco `<lesson_state>`. Para continuar em outro lugar, cole o último bloco (ou a saída de `python3 scripts/lesson.py status`) na nova conversa, junto com as linhas do grafo, e diga `/learn resume`.

## Diferenças em relação ao plugin

- No modo chat ninguém força as regras: o modelo segue o protocolo por instrução. O gate e a citação "Eu esperava: …" tornam desvios visíveis, mas não os impedem.
- O grafo é mais simples: proposições e cadeias em `~/.learning/graph/*.jsonl`, deduplicação só por texto idêntico, sem o pipeline Extract → Audit → Merge.
- Ingestão de vídeo/URL fica por conta das ferramentas de cada provedor; sem acesso, peça ao aluno para colar a transcrição.

## Manutenção

Edite só o `SKILL.md`; depois regenere o `PROMPT.md` (o script de geração está no histórico do commit que criou esta pasta) e rode `uv run pytest tests/skill -v`.
