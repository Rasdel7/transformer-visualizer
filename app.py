import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Transformer Visualizer",
    page_icon="🤗",
    layout="wide"
)

st.title("🤗 Transformer & Attention Visualizer")
st.markdown("Understand the architecture that "
            "powers GPT, BERT and every modern "
            "LLM — interactively.")
st.markdown("---")

# ── Core math ─────────────────────────────────
def softmax(x, axis=-1):
    e_x = np.exp(x - np.max(
        x, axis=axis, keepdims=True))
    return e_x / e_x.sum(
        axis=axis, keepdims=True)

def scaled_dot_product_attention(Q, K, V):
    d_k   = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(d_k)
    weights = softmax(scores)
    output  = weights @ V
    return output, weights, scores

def positional_encoding(seq_len, d_model):
    PE = np.zeros((seq_len, d_model))
    pos = np.arange(seq_len)[:, np.newaxis]
    div = np.exp(
        np.arange(0, d_model, 2) *
        -(np.log(10000.0) / d_model))
    PE[:, 0::2] = np.sin(pos * div)
    PE[:, 1::2] = np.cos(
        pos * div[:d_model//2])
    return PE

def multi_head_attention(tokens,
                          d_model=64,
                          n_heads=4):
    np.random.seed(42)
    d_k = d_model // n_heads
    n   = len(tokens)

    # Random embeddings for demo
    X = np.random.randn(n, d_model)

    all_weights = []
    for h in range(n_heads):
        W_Q = np.random.randn(d_model, d_k)
        W_K = np.random.randn(d_model, d_k)
        W_V = np.random.randn(d_model, d_k)
        Q   = X @ W_Q
        K   = X @ W_K
        V   = X @ W_V
        _, weights, _ = \
            scaled_dot_product_attention(
                Q, K, V)
        all_weights.append(weights)

    return all_weights

def layer_norm(x, eps=1e-6):
    mean = x.mean(axis=-1, keepdims=True)
    std  = x.std(axis=-1, keepdims=True)
    return (x - mean) / (std + eps)

def feed_forward(x, d_ff=256):
    np.random.seed(42)
    d_model = x.shape[-1]
    W1 = np.random.randn(d_model, d_ff) \
         * 0.1
    b1 = np.zeros(d_ff)
    W2 = np.random.randn(d_ff, d_model) \
         * 0.1
    b2 = np.zeros(d_model)
    h  = np.maximum(0, x @ W1 + b1)
    return h @ W2 + b2

# Tokenizer
def simple_tokenize(text):
    tokens = text.lower().split()
    tokens = [t.strip('.,!?;:') for t in tokens]
    return [t for t in tokens if t]

# Sample sentences
SAMPLES = {
    "ML Sentence":
        "the model learns from data",
    "Attention Paper":
        "attention is all you need",
    "Simple":
        "the cat sat on the mat",
    "Tech":
        "deep learning transforms AI research",
    "Custom": ""
}

# Tabs
tab1, tab2, tab3, tab4, tab5, tab6 = \
    st.tabs([
        "🎯 Self-Attention",
        "🔢 Multi-Head Attention",
        "📍 Positional Encoding",
        "🏗️ Full Architecture",
        "🧮 Attention Math",
        "📚 Transformer Guide"
    ])

# Tab 1 — Self-Attention
with tab1:
    st.markdown("### 🎯 Self-Attention Visualizer")
    st.markdown(
        "See how each token attends to "
        "every other token in the sequence.")

    col1, col2 = st.columns([1, 2])

    with col1:
        sample_choice = st.selectbox(
            "Sample sentence:",
            list(SAMPLES.keys()))

        if sample_choice == "Custom":
            input_text = st.text_input(
                "Enter sentence:",
                placeholder=
                    "Type a short sentence...")
        else:
            input_text = SAMPLES[sample_choice]
            st.text_input(
                "Sentence:",
                value=input_text,
                disabled=True)

        d_model = st.select_slider(
            "Embedding dim (d_model):",
            [16, 32, 64, 128], value=32)

        temperature_attn = st.slider(
            "Attention temperature:",
            0.1, 3.0, 1.0, 0.1,
            help="Lower = sharper attention")

        mask_future = st.checkbox(
            "Causal Mask (decoder-style)",
            False)

    with col2:
        if input_text.strip():
            tokens = simple_tokenize(
                input_text)
            n      = len(tokens)

            if n < 2:
                st.warning(
                    "Enter at least 2 words!")
            else:
                np.random.seed(42)
                X = np.random.randn(
                    n, d_model)

                W_Q = np.random.randn(
                    d_model, d_model//2)
                W_K = np.random.randn(
                    d_model, d_model//2)
                W_V = np.random.randn(
                    d_model, d_model//2)

                Q = X @ W_Q
                K = X @ W_K
                V = X @ W_V

                d_k    = d_model // 2
                scores = Q @ K.T / \
                         (np.sqrt(d_k) *
                          temperature_attn)

                if mask_future:
                    mask = np.triu(
                        np.ones((n, n)),
                        k=1) * -1e9
                    scores += mask

                weights = softmax(scores)

                # Attention heatmap
                fig_attn = px.imshow(
                    weights,
                    x=tokens, y=tokens,
                    title='Self-Attention '
                          'Weights',
                    color_continuous_scale=
                        'Blues',
                    zmin=0, zmax=1,
                    text_auto='.2f'
                )
                fig_attn.update_layout(
                    height=450,
                    template='plotly_dark',
                    xaxis_title=
                        'Keys (attended to)',
                    yaxis_title=
                        'Queries (attending from)'
                )
                st.plotly_chart(
                    fig_attn,
                    use_container_width=True)

                st.info(
                    "**Reading:** Row = query "
                    "token. Column = key token. "
                    "Brighter = more attention. "
                    "Each row sums to 1.0.")

    # Attention flow visualization
    if input_text.strip():
        tokens = simple_tokenize(input_text)
        n      = len(tokens)
        if n >= 2:
            st.markdown("---")
            st.markdown(
                "#### 🔗 Attention Flow")
            st.markdown(
                "Select a query token to "
                "see its attention distribution:")

            query_token = st.selectbox(
                "Query token:",
                tokens)
            q_idx = tokens.index(query_token)

            np.random.seed(42)
            X  = np.random.randn(n, 32)
            W_Q = np.random.randn(32, 16)
            W_K = np.random.randn(32, 16)
            Q = X @ W_Q
            K = X @ W_K
            scores  = Q @ K.T / np.sqrt(16)
            weights = softmax(scores)
            q_attn  = weights[q_idx]

            fig_flow = go.Figure()
            colors_flow = [
                '#2ecc71' if i == q_idx
                else '#3498db'
                for i in range(n)]

            fig_flow.add_trace(go.Bar(
                x=tokens,
                y=q_attn,
                marker_color=colors_flow,
                text=[str(round(v, 3))
                      for v in q_attn],
                textposition='outside'
            ))
            fig_flow.update_layout(
                title='"' + query_token +
                      '" attends to:',
                yaxis_title=
                    'Attention Weight',
                yaxis_range=[0, 1.1],
                height=300,
                template='plotly_dark'
            )
            st.plotly_chart(
                fig_flow,
                use_container_width=True)

# Tab 2 — Multi-Head Attention
with tab2:
    st.markdown(
        "### 🔢 Multi-Head Attention")
    st.markdown(
        "Different heads learn to attend "
        "to different aspects of the input.")

    col1, col2 = st.columns([1, 3])

    with col1:
        mha_text = st.text_input(
            "Input sentence:",
            value="attention is all you need")
        n_heads  = st.select_slider(
            "Number of heads:",
            [1, 2, 4, 8], value=4)
        d_model_mha = st.select_slider(
            "d_model:",
            [32, 64, 128], value=64)

    tokens_mha = simple_tokenize(mha_text)
    n_mha      = len(tokens_mha)

    if n_mha >= 2:
        head_weights = multi_head_attention(
            tokens_mha, d_model_mha, n_heads)

        with col2:
            # Show all heads
            cols_h = st.columns(
                min(n_heads, 4))
            for h in range(n_heads):
                with cols_h[h % 4]:
                    w = head_weights[h]
                    fig_h = px.imshow(
                        w,
                        x=tokens_mha,
                        y=tokens_mha,
                        title='Head ' +
                               str(h+1),
                        color_continuous_scale=
                            'Purples',
                        zmin=0, zmax=1
                    )
                    fig_h.update_layout(
                        height=250,
                        template='plotly_dark',
                        margin=dict(
                            l=5, r=5,
                            t=30, b=5),
                        coloraxis_showscale=
                            False,
                        xaxis=dict(
                            tickfont=dict(
                                size=8)),
                        yaxis=dict(
                            tickfont=dict(
                                size=8))
                    )
                    st.plotly_chart(
                        fig_h,
                        use_container_width=True)

        # Average attention
        st.markdown(
            "#### 📊 Average Attention "
            "Across All Heads")
        avg_attn = np.mean(
            head_weights, axis=0)
        fig_avg  = px.imshow(
            avg_attn,
            x=tokens_mha,
            y=tokens_mha,
            title='Average Multi-Head Attention',
            color_continuous_scale='Oranges',
            zmin=0, zmax=1,
            text_auto='.2f'
        )
        fig_avg.update_layout(
            height=400,
            template='plotly_dark'
        )
        st.plotly_chart(
            fig_avg,
            use_container_width=True)

        # Head diversity
        st.markdown(
            "#### 🎯 Head Diversity Analysis")
        diversity = []
        for h in range(n_heads):
            w = head_weights[h]
            entropy = -np.sum(
                w * np.log(w + 1e-10),
                axis=-1).mean()
            max_attn = w.max(axis=-1).mean()
            diversity.append({
                'Head':       'Head ' +
                              str(h+1),
                'Entropy':    round(entropy,
                                     3),
                'Max Attn':   round(max_attn,
                                     3),
                'Focus':      'Broad' if
                              entropy > 1.5
                              else 'Focused'
            })
        div_df = pd.DataFrame(diversity)
        st.dataframe(div_df,
                     use_container_width=True,
                     hide_index=True)
    else:
        st.warning(
            "Enter at least 2 words!")

# Tab 3 — Positional Encoding
with tab3:
    st.markdown("### 📍 Positional Encoding")
    st.markdown(
        "Transformers have no recurrence — "
        "positional encoding injects "
        "sequence order information.")

    col1, col2 = st.columns([1, 2])

    with col1:
        pe_seq_len = st.slider(
            "Sequence length:", 10, 100, 50)
        pe_d_model = st.select_slider(
            "d_model:", [32, 64, 128, 256],
            value=64)
        show_dims  = st.slider(
            "Show first N dimensions:",
            4, min(pe_d_model, 32), 8)

        st.markdown("#### 💡 Key Properties")
        st.markdown("""
        - Each position gets a **unique** vector
        - Nearby positions have **similar** vectors
        - Works for any sequence length
        - **Absolute** positional info via sin/cos
        - Dimension i uses frequency
          `1/10000^(2i/d_model)`
        """)

    with col2:
        PE = positional_encoding(
            pe_seq_len, pe_d_model)

        fig_pe = px.imshow(
            PE[:, :show_dims].T,
            title='Positional Encoding '
                  'Matrix (first ' +
                  str(show_dims) + ' dims)',
            color_continuous_scale='RdBu',
            color_continuous_midpoint=0,
            labels={
                'x': 'Position',
                'y': 'Dimension',
                'color': 'Value'}
        )
        fig_pe.update_layout(
            height=400,
            template='plotly_dark'
        )
        st.plotly_chart(
            fig_pe,
            use_container_width=True)

    # Individual dimension plots
    st.markdown(
        "#### 📈 Individual Dimensions")
    sel_dims = st.multiselect(
        "Select dimensions to plot:",
        list(range(0, min(
            pe_d_model, 16))),
        default=[0, 1, 2, 3])

    if sel_dims:
        fig_dims = go.Figure()
        colors_d = px.colors.qualitative.Set2
        for i, dim in enumerate(sel_dims):
            fig_dims.add_trace(go.Scatter(
                x=list(range(pe_seq_len)),
                y=PE[:, dim],
                mode='lines',
                name='dim ' + str(dim) +
                     (' (sin)' if dim % 2 == 0
                      else ' (cos)'),
                line=dict(
                    color=colors_d[
                        i % len(colors_d)],
                    width=2)
            ))
        fig_dims.update_layout(
            title='Positional Encoding '
                  'by Dimension',
            xaxis_title='Position',
            yaxis_title='Value',
            height=350,
            template='plotly_dark'
        )
        st.plotly_chart(
            fig_dims,
            use_container_width=True)

    # Dot product similarity
    st.markdown(
        "#### 🔗 Position Similarity Matrix")
    st.markdown(
        "How similar are positional "
        "encodings to each other?")
    sim_len = min(pe_seq_len, 30)
    PE_sim  = PE[:sim_len]
    sim_mat = PE_sim @ PE_sim.T
    # Normalize
    norms   = np.linalg.norm(
        PE_sim, axis=1, keepdims=True)
    sim_mat = sim_mat / \
              (norms @ norms.T + 1e-8)

    fig_sim = px.imshow(
        sim_mat,
        title='Cosine Similarity Between '
              'Positional Encodings',
        color_continuous_scale='Viridis',
        zmin=-1, zmax=1
    )
    fig_sim.update_layout(
        height=400,
        template='plotly_dark'
    )
    st.plotly_chart(
        fig_sim,
        use_container_width=True)
    st.info(
        "Nearby positions are similar "
        "(bright diagonal band). "
        "This gives the model relative "
        "position information.")

# Tab 4 — Full Architecture
with tab4:
    st.markdown(
        "### 🏗️ Transformer Architecture")

    arch_type = st.radio(
        "Architecture variant:",
        ["Encoder (BERT-style)",
         "Decoder (GPT-style)",
         "Encoder-Decoder (T5-style)"],
        horizontal=True)

    # Draw architecture
    if "Encoder" in arch_type and \
            "Decoder" not in arch_type:
        blocks = [
            ("Input Tokens",    "#3498db"),
            ("Token Embedding", "#3498db"),
            ("+ Positional Enc","#9b59b6"),
            ("Multi-Head\nSelf-Attention",
             "#e74c3c"),
            ("Add & LayerNorm", "#f39c12"),
            ("Feed Forward\nNetwork",
             "#2ecc71"),
            ("Add & LayerNorm", "#f39c12"),
            ("× N Encoder Layers", "#95a5a6"),
            ("Pooler / CLS Token","#1abc9c"),
            ("Task Head\n(Classification etc)",
             "#e91e63")
        ]
    elif "GPT" in arch_type:
        blocks = [
            ("Input Tokens",      "#3498db"),
            ("Token Embedding",   "#3498db"),
            ("+ Positional Enc",  "#9b59b6"),
            ("Masked Multi-Head\nSelf-Attention",
             "#e74c3c"),
            ("Add & LayerNorm",   "#f39c12"),
            ("Feed Forward\nNetwork",
             "#2ecc71"),
            ("Add & LayerNorm",   "#f39c12"),
            ("× N Decoder Layers","#95a5a6"),
            ("Linear + Softmax",  "#1abc9c"),
            ("Next Token\nPrediction",
             "#e91e63")
        ]
    else:
        blocks = [
            ("Input Tokens",    "#3498db"),
            ("Encoder Stack\n(N layers)",
             "#3498db"),
            ("Encoder Output",  "#9b59b6"),
            ("Target Tokens",   "#2ecc71"),
            ("Masked Self-Attn","#e74c3c"),
            ("Cross-Attention\n(Q from decoder\nK,V from encoder)",
             "#e74c3c"),
            ("FFN + LayerNorm", "#f39c12"),
            ("× N Decoder Layers","#95a5a6"),
            ("Linear + Softmax","#1abc9c"),
            ("Output Tokens",   "#e91e63")
        ]

    fig_arch = go.Figure()
    n_blocks = len(blocks)

    for i, (label, color) in \
            enumerate(blocks):
        y = (n_blocks - i - 1) * 1.5
        fig_arch.add_shape(
            type='rect',
            x0=0.5, y0=y-0.5,
            x1=4.5, y1=y+0.5,
            fillcolor=color,
            line=dict(
                color='white', width=1.5),
            opacity=0.85)
        fig_arch.add_annotation(
            x=2.5, y=y,
            text=label,
            showarrow=False,
            font=dict(
                color='white', size=11),
            align='center')
        if i < n_blocks - 1:
            fig_arch.add_annotation(
                x=2.5,
                y=y - 0.5,
                ax=2.5,
                ay=y - 1.0,
                xref='x', yref='y',
                axref='x', ayref='y',
                showarrow=True,
                arrowhead=2,
                arrowcolor='white',
                arrowwidth=2)

    fig_arch.update_layout(
        showlegend=False,
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            range=[0, 5]),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False),
        plot_bgcolor='#0d1117',
        paper_bgcolor='#0d1117',
        height=700,
        margin=dict(l=20, r=20,
                    t=20, b=20)
    )
    col1, col2 = st.columns([1, 2])

    with col1:
        st.plotly_chart(
            fig_arch,
            use_container_width=True)

    with col2:
        st.markdown(
            "#### 🔍 Component Details")

        components = {
            "Multi-Head Self-Attention": """
**Purpose:** Each token attends to all other tokens.

**Formula:**
Attention(Q,K,V) = softmax(QK^T/√d_k)V
MultiHead = Concat(head_1,...,head_h)W^O
**Why multi-head?**
Different heads capture different relationships:
syntactic, semantic, positional, etc.
""",
            "Feed-Forward Network": """
**Purpose:** Token-wise non-linear transformation.

**Formula:**
FFN(x) = max(0, xW_1 + b_1)W_2 + b_2
**Typically:** d_ff = 4 × d_model
GPT-3: d_model=12288, d_ff=49152

Acts as a "memory" — stores facts
learned during training.
""",
            "Add & LayerNorm": """
**Residual connection:**
x = LayerNorm(x + Sublayer(x))
**Why residual?** Prevents vanishing gradients,
allows gradient highway through deep networks.

**LayerNorm:** Normalizes across feature dim
(not batch dim like BatchNorm).
Stable for variable-length sequences.
""",
            "Positional Encoding": """
Transformers process all tokens in parallel
(unlike RNNs). They have no inherent sense
of order.

Positional encoding adds sequence information:
PE(pos, 2i) = sin(pos/10000^(2i/d))
PE(pos, 2i+1) = cos(pos/10000^(2i/d))
Modern models (BERT, GPT) use **learned**
positional embeddings instead.
"""
        }

        for comp, desc in components.items():
            with st.expander("📌 " + comp):
                st.markdown(desc)

        # Model size comparison
        st.markdown(
            "#### 📊 Famous Model Sizes")
        models_df = pd.DataFrame({
            'Model': [
                'BERT-base', 'BERT-large',
                'GPT-2', 'GPT-3',
                'T5-large', 'GPT-4 (est)',
                'LLaMA-7B', 'Gemini Ultra'
            ],
            'Parameters': [
                '110M', '340M',
                '1.5B', '175B',
                '770M', '~1.8T',
                '7B', '~1T'
            ],
            'Layers': [
                12, 24, 48, 96,
                24, '~120', 32, '~100'
            ],
            'd_model': [
                768, 1024, 1600, 12288,
                1024, '~12800', 4096, '~8192'
            ]
        })
        st.dataframe(models_df,
                     use_container_width=True,
                     hide_index=True)

# Tab 5 — Math
with tab5:
    st.markdown("### 🧮 Attention Math Explorer")

    st.markdown(
        "Compute real attention step by step "
        "with your own Q, K, V matrices.")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 📥 Define Q, K, V")
        n_tokens = st.slider(
            "Number of tokens:", 2, 6, 3)
        d_k      = st.select_slider(
            "Key dimension (d_k):",
            [2, 4, 8, 16], value=4)

        st.markdown("**Query Matrix Q:**")
        np.random.seed(
            st.number_input(
                "Random seed:",
                0, 100, 42))

        Q_rand = np.random.randn(
            n_tokens, d_k)
        K_rand = np.random.randn(
            n_tokens, d_k)
        V_rand = np.random.randn(
            n_tokens, d_k)

        token_labels = [
            "tok_" + str(i+1)
            for i in range(n_tokens)]

        q_df = pd.DataFrame(
            Q_rand.round(2),
            columns=["d" + str(i)
                     for i in range(d_k)],
            index=token_labels)
        st.markdown("**Q (Queries):**")
        st.dataframe(q_df)

        k_df = pd.DataFrame(
            K_rand.round(2),
            columns=["d" + str(i)
                     for i in range(d_k)],
            index=token_labels)
        st.markdown("**K (Keys):**")
        st.dataframe(k_df)

    with col2:
        st.markdown("#### 📤 Step-by-Step")

        # Step 1: Raw scores
        raw_scores = Q_rand @ K_rand.T
        st.markdown(
            "**Step 1: Raw Scores = Q @ K^T**")
        raw_df = pd.DataFrame(
            raw_scores.round(3),
            index=token_labels,
            columns=token_labels)
        st.dataframe(raw_df)

        # Step 2: Scale
        scaled = raw_scores / np.sqrt(d_k)
        st.markdown(
            "**Step 2: Scale by 1/√d_k = " +
            "1/√" + str(d_k) + " = " +
            str(round(1/np.sqrt(d_k), 3)) +
            "**")
        sc_df = pd.DataFrame(
            scaled.round(3),
            index=token_labels,
            columns=token_labels)
        st.dataframe(sc_df)

        # Step 3: Softmax
        attn_weights = softmax(scaled)
        st.markdown(
            "**Step 3: Softmax (rows sum to 1)**")
        sw_df = pd.DataFrame(
            attn_weights.round(3),
            index=token_labels,
            columns=token_labels)
        st.dataframe(sw_df)

        # Step 4: Output
        output = attn_weights @ V_rand
        st.markdown(
            "**Step 4: Output = Weights @ V**")
        out_df = pd.DataFrame(
            output.round(3),
            index=token_labels,
            columns=["d" + str(i)
                     for i in range(d_k)])
        st.dataframe(out_df)

    # Visualization of steps
    fig_steps = go.Figure()
    for i, (matrix, title) in enumerate([
        (raw_scores,   "Raw Scores"),
        (scaled,       "Scaled"),
        (attn_weights, "After Softmax")
    ]):
        fig_steps.add_trace(go.Heatmap(
            z=matrix,
            x=token_labels,
            y=token_labels,
            colorscale='Blues',
            name=title,
            visible=(i == 2),
            showscale=True
        ))

    fig_steps.update_layout(
        title='Attention Computation Steps',
        height=350,
        template='plotly_dark',
        updatemenus=[{
            'buttons': [
                {'args': [
                    {'visible':
                        [i == j
                         for j in range(3)]}],
                 'label': name,
                 'method': 'update'}
                for i, name in enumerate([
                    'Raw Scores',
                    'Scaled',
                    'After Softmax'
                ])
            ],
            'direction': 'left',
            'type': 'buttons',
            'x': 0.5, 'y': 1.15,
            'xanchor': 'center'
        }]
    )
    st.plotly_chart(fig_steps,
                    use_container_width=True)

# Tab 6 — Learn
with tab6:
    st.markdown("### 📚 Transformer Guide")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        #### 🤔 Why Transformers Won

        **Problem with RNNs:**
        - Sequential processing
          (can't parallelize)
        - Long-range dependencies
          degrade with distance
        - Slow to train on GPUs

        **Transformer advantages:**
        - Parallel processing of all tokens
        - Every token directly attends
          to every other token
        - O(1) path length between any
          two tokens (vs O(n) for RNNs)
        - Scales with compute and data

        #### 🔑 Key Innovations (2017)

        1. **Self-attention** replaces
           recurrence entirely
        2. **Positional encoding** handles
           sequence order
        3. **Multi-head attention** captures
           diverse relationships
        4. **Residual connections** enable
           depth
        5. **Layer normalization** stabilizes
           training

        #### 📐 Complexity Comparison

        | Model | Time | Memory | Parallelizable |
        |-------|------|--------|----------------|
        | RNN | O(n) | O(1) | ❌ No |
        | LSTM | O(n) | O(1) | ❌ No |
        | Transformer | O(n²) | O(n²) | ✅ Yes |
        | Linear Attn | O(n) | O(n) | ✅ Yes |

        Quadratic attention is the main
        bottleneck for long contexts.
        """)

    with col2:
        st.markdown("""
        #### 🌳 BERT vs GPT Family

        **BERT (Encoder only):**
        - Bidirectional attention
        - Sees full context
        - Pre-trained with MLM
          (masked language modeling)
        - Best for: Classification,
          NER, QA tasks

        **GPT (Decoder only):**
        - Causal (left-to-right) attention
        - Only sees past tokens
        - Pre-trained with CLM
          (causal/next token prediction)
        - Best for: Generation, completion

        **T5/BART (Encoder-Decoder):**
        - Encoder processes input
        - Decoder generates output
        - Best for: Translation,
          summarization, seq2seq

        #### 🚀 Modern Advances

        **Flash Attention (2022):**
        IO-aware attention — 3-8x faster.

        **RoPE (2021):**
        Rotary positional embeddings.
        Better length generalization.

        **ALiBi:**
        Attention with linear biases.
        Extrapolates to longer sequences.

        **GQA (Grouped Query Attention):**
        Used in LLaMA-2. Reduces KV cache.

        **Mixture of Experts (MoE):**
        GPT-4 likely uses this.
        Only activates subset of params.
        """)

    st.markdown("---")
    st.markdown("#### 🎯 Interview Questions")
    qs = [
        ("What is the attention mechanism?",
         "A way for each token to compute "
         "a weighted sum of all other "
         "token representations. Weights "
         "are computed via dot product of "
         "query and key, then softmax."),
        ("Why scale by √d_k?",
         "Dot products grow large with d_k, "
         "pushing softmax into saturation "
         "region (near-zero gradients). "
         "Scaling keeps magnitudes stable."),
        ("What does each head learn?",
         "Different heads specialize in "
         "different relationships — syntax, "
         "coreference, positional proximity, "
         "semantic similarity, etc."),
        ("Why LayerNorm not BatchNorm?",
         "BatchNorm normalizes across batch "
         "— problematic for variable-length "
         "sequences and small batches. "
         "LayerNorm normalizes across "
         "feature dimension per sample."),
        ("What is the complexity bottleneck?",
         "Self-attention is O(n²) in sequence "
         "length — both time and memory. "
         "This limits context window size."),
    ]
    for q, a in qs:
        with st.expander("❓ " + q):
            st.markdown("**Answer:** " + a)

st.markdown("---")
st.markdown(
    "Built by **Jyotiraditya** | "
    "Transformer & Attention Visualizer | "
    "Phase 4: Deep Learning"
)