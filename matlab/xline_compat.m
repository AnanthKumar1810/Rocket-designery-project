function xline_compat(xval, style, label)
%XLINE_COMPAT Manual vertical marker line (xline() isn't available in
%older Octave/MATLAB releases).
    yl = ylim();
    hold on;
    plot([xval xval], yl, style, 'LineWidth', 1.0);
    text(xval, yl(2), label, 'VerticalAlignment', 'top', 'FontSize', 8);
end
