import click
from pathlib import Path


def _load_pipeline():
    from src.pipeline import Pipeline, configs, preprocess_configs
    return Pipeline, configs, preprocess_configs

@click.group()
def cli():
    """Pipeline command line interface for processing PDF reports and questions."""
    pass

@cli.command()
def download_models():
    """Download required docling models."""
    Pipeline, _, _ = _load_pipeline()
    click.echo("Downloading docling models...")
    Pipeline.download_docling_models()

@cli.command()
@click.option('--parallel/--sequential', default=True, help='Run parsing in parallel or sequential mode')
@click.option('--chunk-size', default=2, help='Number of PDFs to process in each worker')
@click.option('--max-workers', default=10, help='Number of parallel worker processes')
def parse_pdfs(parallel, chunk_size, max_workers):
    """Parse PDF reports with optional parallel processing."""
    Pipeline, _, _ = _load_pipeline()
    root_path = Path.cwd()
    pipeline = Pipeline(root_path)
    
    click.echo(f"Parsing PDFs (parallel={parallel}, chunk_size={chunk_size}, max_workers={max_workers})")
    pipeline.parse_pdf_reports(parallel=parallel, chunk_size=chunk_size, max_workers=max_workers)

@cli.command()
def parse_pdfs_mineru():
    """Parse PDF reports with the MinerU precise parsing API and write project-compatible JSON."""
    Pipeline, _, _ = _load_pipeline()
    root_path = Path.cwd()
    pipeline = Pipeline(root_path)

    click.echo("Parsing PDFs with MinerU...")
    pipeline.parse_pdf_reports_with_mineru()

@cli.command()
def process_mineru_reports():
    """Parse PDFs with the MinerU precise parsing API, then chunk reports and create vector DBs."""
    Pipeline, _, _ = _load_pipeline()
    root_path = Path.cwd()
    pipeline = Pipeline(root_path)

    click.echo("Processing PDFs with MinerU...")
    pipeline.process_mineru_reports()

@cli.command()
@click.option('--max-workers', default=10, help='Number of workers for table serialization')
def serialize_tables(max_workers):
    """Serialize tables in parsed reports using parallel threading."""
    Pipeline, _, _ = _load_pipeline()
    root_path = Path.cwd()
    pipeline = Pipeline(root_path)
    
    click.echo(f"Serializing tables (max_workers={max_workers})...")
    pipeline.serialize_tables(max_workers=max_workers)

@cli.command()
@click.option('--config', type=click.Choice(['ser_tab', 'no_ser_tab']), default='no_ser_tab', help='Configuration preset to use')
def process_reports(config):
    """Process parsed reports through the pipeline stages."""
    Pipeline, _, preprocess_configs = _load_pipeline()
    root_path = Path.cwd()
    run_config = preprocess_configs[config]
    pipeline = Pipeline(root_path, run_config=run_config)
    
    click.echo(f"Processing parsed reports (config={config})...")
    pipeline.process_parsed_reports()

@cli.command()
@click.option('--config', type=click.Choice(['base', 'pdr', 'max', 'max_no_ser_tab', 'max_nst_o3m', 'max_st_o3m', 'ibm_llama70b', 'ibm_llama8b', 'gemini_thinking']), default='base', help='Configuration preset to use')
def process_questions(config):
    """Process questions using the pipeline."""
    Pipeline, configs, _ = _load_pipeline()
    root_path = Path.cwd()
    run_config = configs[config]
    pipeline = Pipeline(root_path, run_config=run_config)
    
    click.echo(f"Processing questions (config={config})...")
    pipeline.process_questions()

@cli.command()
@click.option('--port', default=7860, help='Port for the Gradio app')
@click.option('--share/--no-share', default=False, help='Create a public Gradio share link')
def gradio(port, share):
    """Launch the stock_data RAG Gradio interface."""
    from src.gradio_app import launch

    click.echo(f"Launching Gradio RAG interface on http://127.0.0.1:{port}")
    launch(server_port=port, share=share)

if __name__ == '__main__':
    cli()
