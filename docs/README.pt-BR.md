# xseriesrecomp

[English](../README.md) | **Português (Brasil)**

Roda títulos do Xbox Series em um PC com Windows a partir do **seu próprio dump** do título. O runtime em `runtime/`
carrega o executável do título, responde sozinho às bibliotecas do console e desenha pelo Direct3D 12 na sua placa
de vídeo. O `xsr` é o front end que confere um dump e o inicia; o host de PC adiciona apresentação e suporte a
controles.

## Build

Você precisa de Windows 10 ou 11 (x64), [Rust](https://rustup.rs), Python 3.12 ou mais novo e as Visual Studio
Build Tools ("Desktop development with C++").

```
git clone --recursive <this repository>
cd xseriesrecomp
python build.py
```

O primeiro build demora. Um arquivo de dados é fornecido à parte; veja [docs/SOURCES.md](SOURCES.md).
`python build.py --help` lista as etapas.

## Executar

```
build\xsr.exe doctor                    what is installed and built
build\xsr.exe inspect D:\MyDump         what the dump is and what it needs
build\xsr.exe run D:\MyDump             start it
```

O dump nunca é alterado. As opções de runtime são variáveis de ambiente: [docs/RUNTIME-SWITCHES.md](RUNTIME-SWITCHES.md).

## Estrutura

| Caminho | O que é |
|---|---|
| `runtime/` | O runtime |
| `xsr/` | O front end |
| `host/` | O host de PC (apresentação, controles) |
| `tools/`, `tests/` | Integração com o launcher, ferramentas de medição, testes que não precisam de jogo |
| `docs/` | Como funciona e onde mudar cada coisa |

Mais detalhes: [docs/STRUCTURE.md](STRUCTURE.md) (a árvore), [docs/ARCHITECTURE.md](ARCHITECTURE.md)
(como um título roda), [docs/MEASURING.md](MEASURING.md) (como medir).

## Medições

Última release (03/12/2026), um PC (Ryzen 5 3600, 16 GB, RTX 3050 Laptop 8 GB); quatro execuções de uma cena de
teste, sem geração de quadros, média dos últimos 120 s.

| Medida | Valor |
|---|---|
| Tempo de quadro | 110 ms (execuções: 109,4, 111,7, 108,9, 110,1) |
| FPS (sem geração de quadros) | 9,1 |
| Uso de CPU | 73% |
| Uso de GPU | 94% |
| RAM (processo) | 14,1 GB |
| VRAM | 6,8 GB |

O tempo de quadro varia cerca de 4 ms de uma execução para outra. A placa de vídeo agora é o limite (~100 ms
ocupada por quadro).

## Aviso legal

Este repositório não contém código, dados, assets, shaders ou chaves de nenhum jogo ou firmware de console. Você
precisa do seu próprio dump, obtido legalmente, de um título que você possui. Este projeto não é afiliado nem
endossado pela Microsoft ou por qualquer publisher. As licenças dos projetos que ele inclui estão em
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md); o conjunto é GPL-3.0-or-later ([LICENSE](../LICENSE)).
