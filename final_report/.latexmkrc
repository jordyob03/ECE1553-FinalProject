# Generate local vector exports when rsvg-convert is available.
# With no local export, the svg package uses Inkscape.
my ($rsvg) = grep { -f $_ && -x $_ }
    map { "$_/rsvg-convert" } split /:/, ($ENV{PATH} // '');
if (defined $rsvg) {
    for my $model ('M1', 'M2', 'M3') {
        my $source = "figures/$model.svg";
        next unless -f $source;
        my $export = "figures/" . $model . "_svg-raw.pdf";
        if (!-f $export || -M $source < -M $export) {
            system($rsvg, '--format=pdf', '--output', $export, $source) == 0
                or die "Could not export $source\n";
        }
    }
}
