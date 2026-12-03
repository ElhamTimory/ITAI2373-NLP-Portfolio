"""Interactive LDA/NMF topic charts from the final notebook."""
import numpy as np
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from config.settings import RANDOM_STATE
def make_topic_keyword_explorer(topic_engine, top_n=10):
    """Return a Plotly figure and its (model, topic_id) options."""
    fig = go.Figure()
    options = []

    # Each combination of topic method and topic number becomes one bar trace.
    for method in ('nmf', 'lda'):
        model = getattr(topic_engine, method)
        vectorizer = getattr(topic_engine, f'vectorizer_{method}')
        vocabulary = vectorizer.get_feature_names_out()

        for topic_id, component in enumerate(model.components_):
            highest = np.argsort(component)[-top_n:]
            labels = [str(vocabulary[idx]) for idx in highest]
            weights = [float(component[idx]) for idx in highest]
            options.append((method, topic_id))
            fig.add_trace(go.Bar(
                x=weights, y=labels, orientation='h',
                name=f'{method.upper()} topic {topic_id}',
                visible=(len(options) == 1),
                hovertemplate='Word: %{y}<br>Component weight: %{x:.4f}<extra></extra>'
            ))

    # A dropdown hides all but the selected model/topic trace.
    buttons = []
    for i, (method, topic_id) in enumerate(options):
        visibility = [j == i for j in range(len(options))]
        buttons.append(dict(
            label=f'{method.upper()} | Topic {topic_id}',
            method='update',
            args=[{'visible': visibility},
                  {'title': f'Top words in {method.upper()} topic {topic_id}'}]
        ))

    fig.update_layout(
        title='Top words in NMF topic 0',
        xaxis_title='Word weight (model-specific; NOT a probability)',
        yaxis_title='Top topic words',
        height=510,
        margin=dict(l=100, r=45, t=130, b=75),
        updatemenus=[dict(
            buttons=buttons, direction='down', x=0.0, y=1.22,
            xanchor='left', yanchor='top', showactive=True
        )],
        annotations=[dict(
            text='Select an algorithm and topic:', x=0, y=1.32,
            xref='paper', yref='paper', showarrow=False, xanchor='left'
        )]
    )
    return fig, options

def make_article_topic_map(topic_engine, training_articles, max_articles=350):
    """Project topic mixtures to two dimensions for interactive exploration."""
    required = {'article_id', 'category', 'clean'}
    missing = required - set(training_articles.columns)
    if missing:
        raise ValueError(f'Training articles missing columns: {sorted(missing)}')

    # A modest training-only sample keeps the interactive chart responsive in Colab.
    sample = training_articles.dropna(subset=['clean']).head(max_articles).copy()
    if len(sample) < 3:
        raise ValueError('At least three training articles are needed for the topic map.')

    fig = go.Figure()
    for method in ('nmf', 'lda'):
        model = getattr(topic_engine, method)
        vectorizer = getattr(topic_engine, f'vectorizer_{method}')
        document_features = vectorizer.transform(sample['clean'].tolist())
        topic_weights = model.transform(document_features)

        # Normalize document weights for comparable dominant-topic assignment.
        totals = topic_weights.sum(axis=1, keepdims=True)
        normalized = topic_weights / np.maximum(totals, 1e-12)
        dominant_topic = np.argmax(normalized, axis=1)
        dominant_strength = normalized[np.arange(len(sample)), dominant_topic]

        # PCA projects the topic mixtures, not the raw articles, to a 2D chart.
        # Each model gets its own projection, so do not compare coordinates.
        coordinates = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(normalized)
        hover_labels = [
            f'Article: {article_id}<br>Known BBC category: {category}'
            f'<br>Dominant {method.upper()} topic: {int(topic)}'
            f'<br>Relative topic weight: {float(weight):.3f}'
            for article_id, category, topic, weight in zip(
                sample['article_id'], sample['category'], dominant_topic, dominant_strength
            )
        ]
        fig.add_trace(go.Scattergl(
            x=coordinates[:, 0], y=coordinates[:, 1],
            mode='markers', name=method.upper(),
            visible=(method == 'nmf'),
            text=hover_labels, hovertemplate='%{text}<extra></extra>',
            marker=dict(
                color=dominant_topic.astype(int), colorscale='Viridis',
                cmin=-0.5, cmax=topic_engine.n_topics - 0.5,
                size=8, opacity=0.78,
                colorbar=dict(title='Topic ID', dtick=1),
                showscale=True
            )
        ))

    fig.update_layout(
        title=f'NMF article topic map ({len(sample)} training articles)',
        xaxis_title='Topic-mixture PCA component 1',
        yaxis_title='Topic-mixture PCA component 2',
        height=565,
        margin=dict(l=65, r=80, t=125, b=70),
        updatemenus=[dict(
            buttons=[
                dict(label=f'{method.upper()} article map', method='update',
                     args=[{'visible': [method == 'nmf', method == 'lda']},
                           {'title': f'{method.upper()} article topic map ({len(sample)} training articles)'}])
                for method in ('nmf', 'lda')
            ], x=0.0, y=1.19, xanchor='left', yanchor='top',
            direction='down', showactive=True
        )],
        annotations=[dict(
            text='Select the topic model:', x=0, y=1.27,
            xref='paper', yref='paper', showarrow=False, xanchor='left'
        )]
    )
    return fig, sample
