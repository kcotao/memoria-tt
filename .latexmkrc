# latexmk: compila con pdflatex, bibtex y el glosario de siglas (glossaries, tipo acronym).
# Uso: latexmk -pdf -outdir=build main.tex   (LaTeX Workshop lo llama solo al guardar)
$pdf_mode = 1;
$out_dir = 'build';

add_cus_dep('acn', 'acr', 0, 'makeglossaries');
add_cus_dep('glo', 'gls', 0, 'makeglossaries');
$clean_ext .= ' acr acn alg glo gls glg ist glsdefs tdo';

sub makeglossaries {
    my ($base_name, $path) = fileparse($_[0]);
    my @args = ('-q', $base_name);
    unshift @args, '-d', $path if $path;
    return system('makeglossaries', @args);
}
