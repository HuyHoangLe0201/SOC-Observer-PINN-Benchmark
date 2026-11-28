"""
Academic Conceptual Figure (Fig. 1) for eTransportation (Elsevier):
Evolution of EV battery SOC estimation, position of the exogenously decoupled PIDKF,
and future research horizons. Refined publication-grade polish: subtle offset card
shadows, vertical gradient fills, colored accent bars, ringed timeline nodes, and
highlighted 2026 badge while keeping one clear concept per box.
Outputs strictly to submission_etransportation/fig1.{pdf,png}.
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_conceptual_figures import compile_vector_and_png


def get_timeline_tex():
    """Return polished publication-grade LaTeX + TikZ source for Fig. 1 (17.0 cm width)."""
    return r"""\documentclass[10pt]{article}
\usepackage[paperwidth=17.6cm,paperheight=6.1cm,margin=0.3cm]{geometry}
\pagestyle{empty}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb}
\usepackage{mathptmx}
\usepackage{xcolor}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,decorations.pathreplacing}

% Restrained academic palette
\definecolor{ink}{RGB}{35,35,35}
\definecolor{midgray}{RGB}{120,125,130}
\definecolor{lightbg}{RGB}{246,247,249}
\definecolor{okblue}{RGB}{0,98,155}
\definecolor{okver}{RGB}{185,65,20}
\definecolor{okgreen}{RGB}{0,130,95}

\begin{document}\noindent
\begin{tikzpicture}[
    x=1cm, y=1cm,
    >=Stealth,
    text=ink,
    font=\fontsize{7.8}{9.2}\selectfont,
]

% =========================================================================
% TOP ROW: ESTIMATION PARADIGM CARDS (y = 3.04 .. 4.54, h = 1.50 cm)
% Subtle offset shadow + soft vertical gradient + crisp 0.09 cm top bar
% =========================================================================
\foreach \xzero/\xone in {0.00/3.20, 3.45/6.65, 6.90/10.10} {
    \fill[ink!8, rounded corners=1.5pt] (\xzero+0.04, 3.00) rectangle (\xone+0.04, 4.50);
    \shade[top color=okblue!9, bottom color=white, rounded corners=1.5pt]
        (\xzero, 3.04) rectangle (\xone, 4.54);
    \begin{scope}
        \clip[rounded corners=1.5pt] (\xzero, 3.04) rectangle (\xone, 4.54);
        \fill[okblue!85] (\xzero, 4.45) rectangle (\xone, 4.54);
    \end{scope}
    \draw[okblue!70, line width=0.55pt, rounded corners=1.5pt] (\xzero, 3.04) rectangle (\xone, 4.54);
}

% Col 4: Highlighted Proposed PIDKF top card
\fill[ink!10, rounded corners=1.5pt] (10.39, 3.00) rectangle (13.59, 4.50);
\shade[top color=okgreen!16, bottom color=okgreen!3, rounded corners=1.5pt]
    (10.35, 3.04) rectangle (13.55, 4.54);
\begin{scope}
    \clip[rounded corners=1.5pt] (10.35, 3.04) rectangle (13.55, 4.54);
    \fill[okgreen] (10.35, 4.44) rectangle (13.55, 4.54);
\end{scope}
\draw[okgreen, line width=0.95pt, rounded corners=1.5pt] (10.35, 3.04) rectangle (13.55, 4.54);

% Col 5: Next-Generation BMS top card
\fill[ink!7, rounded corners=1.5pt] (13.84, 3.00) rectangle (17.04, 4.50);
\shade[top color=midgray!14, bottom color=white, rounded corners=1.5pt]
    (13.80, 3.04) rectangle (17.00, 4.54);
\begin{scope}
    \clip[rounded corners=1.5pt] (13.80, 3.04) rectangle (17.00, 4.54);
    \fill[midgray!70] (13.80, 4.45) rectangle (17.00, 4.54);
\end{scope}
\draw[midgray!80, dashed, line width=0.6pt, rounded corners=1.5pt] (13.80, 3.04) rectangle (17.00, 4.54);

\node[anchor=center, align=center, text width=2.92cm] at (1.60, 3.76)
    {\hyphenpenalty=10000\exhyphenpenalty=10000{\fontsize{7.4}{8.5}\selectfont\bfseries Electrochemical Models}\\[3.5pt]{\fontsize{6.8}{8.0}\selectfont\color{ink!85}First-principles P2D and\\single-particle PDEs}};

\node[anchor=center, align=center, text width=2.92cm] at (5.05, 3.76)
    {\hyphenpenalty=10000\exhyphenpenalty=10000{\fontsize{7.4}{8.5}\selectfont\bfseries Model-Based Observers}\\[3.5pt]{\fontsize{6.8}{8.0}\selectfont\color{ink!85}Lumped equivalent-circuit\\EKF, UKF, DEKF, SMO}};

\node[anchor=center, align=center, text width=2.92cm] at (8.50, 3.76)
    {\hyphenpenalty=10000\exhyphenpenalty=10000{\fontsize{7.4}{8.5}\selectfont\bfseries Data-Driven \& Hybrid}\\[3.5pt]{\fontsize{6.8}{8.0}\selectfont\color{ink!85}Sequence networks, PINNs,\\and coupled NN--KF}};

\node[anchor=center, align=center, text width=2.92cm] at (11.95, 3.76)
    {\hyphenpenalty=10000\exhyphenpenalty=10000{\fontsize{7.4}{8.5}\selectfont\bfseries\color{okgreen!85!black}Decoupled PIDKF}\\[3.5pt]{\fontsize{6.8}{8.0}\selectfont\color{ink}Dual EKF with passive\\residual (this work)}};

\node[anchor=center, align=center, text width=2.92cm] at (15.40, 3.76)
    {\hyphenpenalty=10000\exhyphenpenalty=10000{\fontsize{7.4}{8.5}\selectfont\bfseries Next-Generation BMS}\\[3.5pt]{\fontsize{6.8}{8.0}\selectfont\color{ink!85}Multi-scale edge--cloud and\\post-lithium control}};

% =========================================================================
% MIDDLE CHRONOLOGICAL SPINE: RIBBON TRACK + RINGED JUNCTIONS + YEAR PILLS
% =========================================================================
\fill[midgray!18] (0.00, 2.53) rectangle (16.82, 2.61);
\draw[midgray!50, line width=0.4pt] (0.00, 2.61) -- (16.82, 2.61) (0.00, 2.53) -- (16.82, 2.53);
\draw[-{Stealth[length=2.1mm, width=1.6mm]}, line width=0.8pt, draw=midgray!90!black] (16.50, 2.57) -- (17.06, 2.57);

% Cols 1-3 vertical stems + ringed dots + shaded year pills
\foreach \xc/\yr in {1.60/{1990s--2000s}, 5.05/{2000s--2010s}, 8.50/{2018--2025}} {
    \draw[okblue!75, line width=0.55pt] (\xc, 3.04) -- (\xc, 2.74);
    \draw[okver!75, line width=0.55pt] (\xc, 2.40) -- (\xc, 2.10);
    \filldraw[fill=white, draw=okblue!80, line width=0.6pt] (\xc, 3.04) circle (1.5pt);
    \filldraw[fill=white, draw=okver!80, line width=0.6pt] (\xc, 2.10) circle (1.5pt);
    \fill[ink!8, rounded corners=1.5pt] (\xc-0.985, 2.37) rectangle (\xc+1.065, 2.71);
    \shade[top color=white, bottom color=okblue!8, rounded corners=1.5pt]
        (\xc-1.025, 2.40) rectangle (\xc+1.025, 2.74);
    \draw[okblue!75, line width=0.6pt, rounded corners=1.5pt]
        (\xc-1.025, 2.40) rectangle (\xc+1.025, 2.74);
    \node[font=\fontsize{7.1}{8.1}\selectfont\bfseries, text=ink] at (\xc, 2.57) {\yr};
}

% Col 4 highlighted solid green 2026 badge
\draw[okgreen, line width=0.65pt] (11.95, 3.04) -- (11.95, 2.74);
\draw[okgreen, line width=0.65pt] (11.95, 2.40) -- (11.95, 2.10);
\filldraw[fill=white, draw=okgreen, line width=0.65pt] (11.95, 3.04) circle (1.5pt);
\filldraw[fill=white, draw=okgreen, line width=0.65pt] (11.95, 2.10) circle (1.5pt);
\fill[ink!10, rounded corners=1.5pt] (10.965, 2.37) rectangle (13.015, 2.71);
\fill[okgreen, rounded corners=1.5pt] (10.925, 2.40) rectangle (12.975, 2.74);
\draw[okgreen!80!black, line width=0.75pt, rounded corners=1.5pt] (10.925, 2.40) rectangle (12.975, 2.74);
\node[font=\fontsize{7.2}{8.2}\selectfont\bfseries, text=white] at (11.95, 2.57) {2026};

% Col 5 future pill
\draw[midgray!85, line width=0.55pt] (15.40, 3.04) -- (15.40, 2.74);
\draw[midgray!85, line width=0.55pt] (15.40, 2.40) -- (15.40, 2.10);
\filldraw[fill=white, draw=midgray!85, line width=0.6pt] (15.40, 3.04) circle (1.5pt);
\filldraw[fill=white, draw=midgray!85, line width=0.6pt] (15.40, 2.10) circle (1.5pt);
\fill[ink!7, rounded corners=1.5pt] (14.415, 2.37) rectangle (16.465, 2.71);
\shade[top color=white, bottom color=lightbg, rounded corners=1.5pt]
    (14.375, 2.40) rectangle (16.425, 2.74);
\draw[midgray!85, dashed, line width=0.6pt, rounded corners=1.5pt]
    (14.375, 2.40) rectangle (16.425, 2.74);
\node[font=\fontsize{7.1}{8.1}\selectfont\bfseries, text=ink] at (15.40, 2.57) {2027--2030+};

% =========================================================================
% BOTTOM ROW: BOTTLENECK / BREAKTHROUGH CARDS (y = 0.72 .. 2.10, h = 1.38 cm)
% Offset shadow + soft vertical gradient + crisp 0.08 cm left accent stripe
% =========================================================================
% Col 5 bottom card
\foreach \xzero/\xone in {0.00/3.20, 3.45/6.65, 6.90/10.10} {
    \fill[ink!7, rounded corners=1.5pt] (\xzero+0.04, 0.62) rectangle (\xone+0.04, 2.06);
    \shade[top color=okver!10, bottom color=white, rounded corners=1.5pt]
        (\xzero, 0.66) rectangle (\xone, 2.10);
    \begin{scope}
        \clip[rounded corners=1.5pt] (\xzero, 0.66) rectangle (\xone, 2.10);
        \fill[okver!85] (\xzero, 0.66) rectangle (\xzero+0.07, 2.10);
    \end{scope}
    \draw[okver!70, line width=0.55pt, rounded corners=1.5pt] (\xzero, 0.66) rectangle (\xone, 2.10);
}

% Col 4 bottom card
\fill[ink!10, rounded corners=1.5pt] (10.39, 0.62) rectangle (13.59, 2.06);
\shade[top color=okgreen!15, bottom color=okgreen!3, rounded corners=1.5pt]
    (10.35, 0.66) rectangle (13.55, 2.10);
\begin{scope}
    \clip[rounded corners=1.5pt] (10.35, 0.66) rectangle (13.55, 2.10);
    \fill[okgreen] (10.35, 0.66) rectangle (10.42, 2.10);
\end{scope}
\draw[okgreen, line width=0.9pt, rounded corners=1.5pt] (10.35, 0.66) rectangle (13.55, 2.10);

% Col 5 bottom card
\fill[ink!7, rounded corners=1.5pt] (13.84, 0.62) rectangle (17.04, 2.06);
\shade[top color=okblue!7, bottom color=white, rounded corners=1.5pt]
    (13.80, 0.66) rectangle (17.00, 2.10);
\begin{scope}
    \clip[rounded corners=1.5pt] (13.80, 0.66) rectangle (17.00, 2.10);
    \fill[midgray!70] (13.80, 0.66) rectangle (13.87, 2.10);
\end{scope}
\draw[midgray!80, dashed, line width=0.55pt, rounded corners=1.5pt] (13.80, 0.66) rectangle (17.00, 2.10);

\node[anchor=center, align=center, text width=2.94cm] at (1.63, 1.38)
    {\hyphenpenalty=10000\exhyphenpenalty=10000{\color{okver}\fontsize{7.2}{8.3}\selectfont\bfseries Computational bottleneck}\\[3pt]{\fontsize{6.75}{7.9}\selectfont Too heavy for real-time\\onboard microcontrollers}};

\node[anchor=center, align=center, text width=2.94cm] at (5.08, 1.38)
    {\hyphenpenalty=10000\exhyphenpenalty=10000{\color{okver}\fontsize{7.2}{8.3}\selectfont\bfseries Parameter \& plateau drift}\\[3pt]{\fontsize{6.75}{7.9}\selectfont Priors drift with aging;\\flat LFP OCV masks SOC}};

\node[anchor=center, align=center, text width=2.94cm] at (8.53, 1.38)
    {\hyphenpenalty=10000\exhyphenpenalty=10000{\color{okver}\fontsize{7.2}{8.3}\selectfont\bfseries Kalman gain instability}\\[3pt]{\fontsize{6.75}{7.9}\selectfont Network gradients perturb\\the observer gain matrix}};

\node[anchor=center, align=center, text width=2.94cm] at (11.98, 1.38)
    {\hyphenpenalty=10000\exhyphenpenalty=10000{\color{okgreen!85!black}\fontsize{7.2}{8.3}\selectfont\bfseries Physics-governed \& fast}\\[3pt]{\fontsize{6.75}{7.9}\selectfont Physics-only gain, online\\tracking, MCU-ready}};

\node[anchor=center, align=center, text width=2.94cm] at (15.43, 1.38)
    {\hyphenpenalty=10000\exhyphenpenalty=10000{\color{ink}\fontsize{7.2}{8.3}\selectfont\bfseries Future research horizons}\\[3pt]{\fontsize{6.75}{7.9}\selectfont Sub-zero plating safety,\\new chemistries, twins}};

% =========================================================================
% BOTTOM SECTION BRACES (y = 0.45) WITH SUBTLE PILL LABELS (y = 0.22)
% =========================================================================
\draw[decorate, decoration={brace, amplitude=3.5pt, mirror}, draw=midgray, line width=0.55pt]
    (0.05, 0.45) -- (10.05, 0.45);
\node[anchor=north, fill=lightbg, rounded corners=1pt, inner xsep=4pt, inner ysep=1.5pt, font=\fontsize{7.6}{9.0}\selectfont]
    at (5.05, 0.21) {\textbf{(a)} Prior estimation paradigms and deployment bottlenecks};

\draw[decorate, decoration={brace, amplitude=3.5pt, mirror}, draw=midgray, line width=0.55pt]
    (10.35, 0.45) -- (13.55, 0.45);
\node[anchor=north, fill=okgreen!8, rounded corners=1pt, inner xsep=4pt, inner ysep=1.5pt, font=\fontsize{7.6}{9.0}\selectfont]
    at (11.95, 0.21) {\textbf{(b)} Proposed PIDKF};

\draw[decorate, decoration={brace, amplitude=3.5pt, mirror}, draw=midgray, line width=0.55pt]
    (13.80, 0.45) -- (17.00, 0.45);
\node[anchor=north, fill=lightbg, rounded corners=1pt, inner xsep=4pt, inner ysep=1.5pt, font=\fontsize{7.6}{9.0}\selectfont]
    at (15.40, 0.21) {\textbf{(c)} Future outlook};

\end{tikzpicture}
\end{document}
"""


def build_etransportation_timeline(out_dir=None):
    ws_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if out_dir is None:
        out_dir = os.path.join(ws_root, "submission_etransportation")
    tex = get_timeline_tex()
    with tempfile.TemporaryDirectory() as tmpdir:
        compile_vector_and_png(tex, "fig1", [tmpdir, out_dir], dpi=600)


if __name__ == "__main__":
    build_etransportation_timeline()
