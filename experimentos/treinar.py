"""Um treino da escada por chamada (seção 5.2 do plano). Ex.:

    python experimentos/treinar.py --base brax --arch effb0 --seed 42 --degrau E0
    python experimentos/treinar.py --base chexpert --arch effb0 --seed 42 --degrau E0 --cenario2-prop 0.5 --cenario2-rep 1
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comum  # noqa: E402


def argumentos(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', choices=['chexpert', 'brax'], required=True)
    ap.add_argument('--arch', choices=list(comum.ARCHS), default='effb0')
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--degrau', choices=list(comum.DEGRAUS), required=True)
    ap.add_argument('--incerteza', choices=['ones', 'zeros', 'ignorar'])
    ap.add_argument('--pos-weight', choices=['sim', 'nao'])
    ap.add_argument('--pos-weight-max', type=float, default=50)
    ap.add_argument('--aumento', choices=['sim', 'nao'])
    ap.add_argument('--reponderar', choices=['nenhum', 'sexo', 'sexo_faixa', 'sexo_faixa_rotulo'])
    ap.add_argument('--peso-max', type=float, default=10)
    ap.add_argument('--cenario2-prop', type=float)
    ap.add_argument('--cenario2-rep', type=int)
    ap.add_argument('--cenario2b-prop', type=float, help='Cenário 2b (idade): proporção de 80+ no treino')
    ap.add_argument('--cenario2b-rep', type=int)
    ap.add_argument('--limite-pacientes', type=int)
    ap.add_argument('--max-epocas-teste', type=int)
    ap.add_argument('--saida')
    return ap.parse_args(argv)


def parametros(a):
    """Parâmetros efetivos: o degrau define os padrões e as flags explícitas os sobrescrevem."""
    d = dict(comum.DEGRAUS[a.degrau])
    if a.incerteza: d['incerteza'] = a.incerteza
    if a.pos_weight: d['pos_weight'] = a.pos_weight == 'sim'
    if a.aumento: d['aumento'] = a.aumento == 'sim'
    if a.reponderar: d['reponderar'] = a.reponderar
    eh_c2, eh_c2b = a.cenario2_prop is not None, a.cenario2b_prop is not None
    if eh_c2:
        assert a.cenario2_rep is not None and a.base == 'chexpert'
    if eh_c2b:
        assert a.cenario2b_rep is not None and a.base == 'chexpert' and not eh_c2
    if a.saida:
        saida = Path(a.saida)
    else:
        sub = 'cenario2_e0' if eh_c2 else 'cenario2b_e0' if eh_c2b else a.base
        saida = comum.TRABALHO / ('ablacao_testes' if (a.limite_pacientes or a.max_epocas_teste) else 'ablacao') / sub
    return dict(base=a.base, arch=a.arch, seed=a.seed, degrau=a.degrau, saida=saida,
                pos_weight_max=a.pos_weight_max, peso_max=a.peso_max, cenario2_prop=a.cenario2_prop,
                cenario2_rep=a.cenario2_rep, cenario2b_prop=a.cenario2b_prop, cenario2b_rep=a.cenario2b_rep,
                limite_pacientes=a.limite_pacientes,
                max_epocas_teste=a.max_epocas_teste, **d)


if __name__ == '__main__':
    p = parametros(argumentos())
    comum.treinar(**p)
