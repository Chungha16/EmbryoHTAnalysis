function [T, candIdx] = oob_top_candidates(X, y, featureNames, TOPK, NTREES, SEED, R, varargin)
% Compute OOB permutation importance manually (without built-in functions) and select top-K candidates
% R: number of permutation repeats (default: 10)

% ------- Option parser -------
p = inputParser;
addParameter(p,'MakePlot',true,@islogical);
addParameter(p,'SaveFig',false,@islogical);
addParameter(p,'FigPath','oob_oobimp_topk.png',@(s)ischar(s) || isstring(s));
parse(p,varargin{:});
MakePlot = p.Results.MakePlot;
SaveFig  = p.Results.SaveFig;
FigPath  = char(p.Results.FigPath);


% ------- Default settings -------
if nargin < 7 || isempty(R), R = 10; end
if ~iscategorical(y), y = categorical(y); end
if nargin < 3 || isempty(featureNames)
    featureNames = arrayfun(@(j) sprintf('f%d', j), 1:size(X,2), 'UniformOutput', false);
end

rng(SEED,'twister');

% 1) Train Random Forest (OOB on)
rf = TreeBagger(NTREES, X, y, 'Method','classification', 'OOBPrediction','On');
cls = categories(y); posClass = cls{end};
[~, posIdx] = ismember(posClass, rf.ClassNames);

% 2) OOB Mask
OOB = getOOBMask(rf);                  % [N x T] logical
[N, T] = size(OOB);
counts = sum(OOB,2);
mask = counts > 0;

% 3) Per-tree probabilities → OOB-averaged base AUC
posProb_tree = zeros(N, T);
for t = 1:T
    [~, scr_t] = predict(rf, X, 'Trees', t);
    posProb_tree(:,t) = scr_t(:, posIdx);
end
baseProb = sum(posProb_tree .* double(OOB), 2) ./ max(counts,1);
baseProb = baseProb(mask);
y_base   = y(mask);
[~,~,~, baseAUC] = perfcurve(y_base, baseProb, posClass);

% 4) Feature-wise OOB permutation ΔAUC (mean over R repeats + 95% CI)
P = size(X,2);
imp_mean = zeros(P,1);
imp_ci95 = zeros(P,1);

for j = 1:P
    drops = zeros(R,1);
    for r = 1:R
        rng(SEED*1e6 + j*1e3 + r, 'twister');

        posProb_perm = zeros(N, T);
        for t = 1:T
            idx = OOB(:,t); if ~any(idx), continue; end
            Xperm = X;
            rows = find(idx);
            perm = rows(randperm(numel(rows)));      % Shuffle only the OOB rows
            Xperm(rows, j) = Xperm(perm, j);

            [~, scr_p] = predict(rf, Xperm, 'Trees', t);
            posProb_perm(:,t) = scr_p(:, posIdx);
        end

        permProb = sum(posProb_perm .* double(OOB), 2) ./ max(counts,1);
        permProb = permProb(mask);
        [~,~,~, auc_p] = perfcurve(y_base, permProb, posClass);

        drops(r) = baseAUC - auc_p;                  % ΔAUC
    end
    imp_mean(j) = mean(drops);
    if R > 1
        imp_ci95(j) = 1.96 * (std(drops) / sqrt(R)); % 95% CI
    else
        imp_ci95(j) = 0;
    end
end

% 5) Sorting / candidate selection + table
[~, orderAll] = sort(imp_mean, 'descend');
candIdx = orderAll(1:min(TOPK, numel(orderAll)));

T = table(featureNames(:), imp_mean(:), imp_ci95(:), ...
          'VariableNames', {'Feature','OOBImportance','CI95'});
T = sortrows(T, 'OOBImportance', 'descend');

fprintf('Selected %d OOB-based candidates:\n', numel(candIdx));
disp(featureNames(candIdx)');

% 6) plot
if MakePlot
    names_all = featureNames(orderAll);
    mean_all  = imp_mean(orderAll);
    ci_all    = imp_ci95(orderAll);

    figure('Color','w','Position',[120 120 520 280 + 22*numel(names_all)]);
    barh(mean_all, 'FaceColor',[1.0 0.84 0.0], 'EdgeColor','none'); hold on;
    yt = 1:numel(names_all);
    for i = 1:numel(names_all)
        xL = mean_all(i) - ci_all(i);
        xR = mean_all(i) + ci_all(i);
        line([xL xR], [i i], 'Color','k','LineWidth',1.2);
        line([xL xL], [i-0.15 i+0.15], 'Color','k','LineWidth',1.2);
        line([xR xR], [i-0.15 i+0.15], 'Color','k','LineWidth',1.2);
    end
    set(gca,'YDir','reverse','YTick',yt,'YTickLabel',names_all, ...
        'TickLabelInterpreter','none','FontSize',10);
    xlabel('\DeltaAUC (OOB; mean drop when permuted)');
    title(sprintf('OOB Permutation Importance (All Features)  |  R=%d, Trees=%d', ...
          R, NTREES));
    grid on; box off;

    if SaveFig
        exportgraphics(gcf, FigPath, 'Resolution', 200);
        fprintf('Saved figure: %s\n', FigPath);
    end
end
end

% 
function OOB = getOOBMask(rf)
% get OOB mask with maximum compatibility across MATLAB versions
if isprop(rf,'OOBIndices') && ~isempty(rf.OOBIndices)
    OOB = rf.OOBIndices;            % Recommended: properties available in most versions
elseif any(strcmp(methods(rf),'oobIndices'))
    OOB = oobIndices(rf);           % Note: some methods may vary by version
else
error(['This MATLAB installation does not provide access to TreeBagger OOB indices. ' ...
       'Please check the version or installation status of the Statistics and Machine Learning Toolbox.']);
end
end