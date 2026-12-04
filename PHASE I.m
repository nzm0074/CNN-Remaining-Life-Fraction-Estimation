%% Reproducibility (MUST be first)
rng(42,'twister');
% ---- Metadata Dropout Configuration ----
metaDropProb = 0.4;   % 40% probability to DROP metadata during TRAINING
% --------- CONFIGURATION ---------
imageFolder = './Thermograms/';
metadataFile = './metadata.xlsx';
backboneName = 'vgg16';
numLoadLevels = 13;
numImagesPerLevel = 10;
configurations = ["1-row","2-row","4-row"];
numConfigs = numel(configurations);%% ---- FIXED ROI DEFINITION (USED EVERYWHERE) ----


switch backboneName
    case 'googlenet'
        inputImageSize = [224 224 3];
        featureLayerName = 'pool5-7x7_s1';
        removeLayerNames = {'loss3-classifier','prob','output','pool5-drop_7x7_s1'};
    case 'resnet18'
        inputImageSize = [224 224 3];
        featureLayerName = 'pool5';
        removeLayerNames = {'fc1000','prob','ClassificationLayer_fc1000'};
    case 'vgg16'
        inputImageSize = [224 224 3];
        featureLayerName = 'fc7';
        removeLayerNames = {'relu7','drop7','fc8','prob','output'};
    otherwise
        error('Unsupported backbone: %s', backboneName);
end

% Feature weights
w_load   = 1.0;
w_cycles = 1.0;
w_damage = 1.0;
w_config = 1.0;

%% STEP 1: Load Metadata (robust)
tbl = metadata_embedded();

% Pre-create newTbl with explicit VariableTypes to avoid type-mismatch issues
newTbl = table( ...
    string.empty, string.empty, {}, string.empty, ...
    zeros(0,1), zeros(0,1), zeros(0,1), zeros(0,1), ...
    'VariableNames', {'SpecimenID','Configuration','ConfigVec', ...
                      'ImagePath','LoadLevel','CyclesSoFar', ...
                      'LifeFraction','Damage'});


for i = 1:height(tbl)
    % Force textual metadata to string
    specID = string(tbl.SpecimenID{i});
    config = string(tbl.Configuration{i});
    
    % find configuration index robustly
    configIdx = find(configurations == config);
    if isempty(configIdx)
        warning('Specimen %s has unknown configuration "%s" — skipping', specID, config);
        continue;
    end
    configVec = zeros(1, numConfigs);
    configVec(configIdx) = 1;
    
    % totalCycles - force numeric
    totalCycles_raw = tbl.TotalCyclesToFailure(i);
    if isstring(totalCycles_raw) || ischar(totalCycles_raw)
        totalCycles = str2double(string(totalCycles_raw));
    else
        totalCycles = double(totalCycles_raw);
    end
    if isnan(totalCycles)
        warning('TotalCyclesToFailure missing or NaN for specimen %s — skipping', specID);
        continue;
    end
    
    cumPrev = 0;
    for j = 1:numLoadLevels
        loadCol   = sprintf('LoadLevel%d', j);
        cyclesCol = sprintf('CyclesApplied%d', j);
        damageCol = sprintf('Damage%d', j);
        
        % --- Load level (must be numeric scalar) ---
        if ismember(loadCol, tbl.Properties.VariableNames) && ~ismissing(tbl{i, loadCol})
            loadLevel_raw = tbl{i, loadCol};
            if iscell(loadLevel_raw), loadLevel_raw = loadLevel_raw{1}; end
            if isstring(loadLevel_raw) || ischar(loadLevel_raw)
                loadLevel = str2double(string(loadLevel_raw));
            else
                loadLevel = double(loadLevel_raw);
            end
            if isnan(loadLevel)
                % skip this level if load is not valid
                continue;
            end
        else
            continue; % no load column => skip level
        end

        % --- Cycles applied at this level (may be empty => NaN) ---
        if ismember(cyclesCol, tbl.Properties.VariableNames) && ~ismissing(tbl{i, cyclesCol})
            cyclesLevel_raw = tbl{i, cyclesCol};
            if iscell(cyclesLevel_raw), cyclesLevel_raw = cyclesLevel_raw{1}; end
            if isstring(cyclesLevel_raw) || ischar(cyclesLevel_raw)
                cyclesLevel = str2double(string(cyclesLevel_raw));
            else
                cyclesLevel = double(cyclesLevel_raw);
            end
        else
            cyclesLevel = NaN;
        end

        % --- Damage value at this level (may be empty => NaN) ---
        if ismember(damageCol, tbl.Properties.VariableNames) && ~ismissing(tbl{i, damageCol})
            damageVal_raw = tbl{i, damageCol};
            if iscell(damageVal_raw), damageVal_raw = damageVal_raw{1}; end
            if isstring(damageVal_raw) || ischar(damageVal_raw)
                damageVal = str2double(string(damageVal_raw));
            else
                damageVal = double(damageVal_raw);
            end
        else
            damageVal = NaN;
        end
        
        cyclesSoFar     = cumPrev;   % cycles completed BEFORE this load level
        remainingCycles = max(totalCycles - cyclesSoFar, 0);
lifeFraction    = remainingCycles / totalCycles;


        for k = 1:numImagesPerLevel
            imgCol = sprintf('ImagePath%d_%d', j, k);
            if ismember(imgCol, tbl.Properties.VariableNames) && ~ismissing(tbl{i, imgCol})
                imgEntry = tbl{i, imgCol};
                if iscell(imgEntry), imgEntry = imgEntry{1}; end
                % force image filename to string
                imgName = string(imgEntry);
                imagePath = fullfile(imageFolder, config, specID, char(imgName));
                if ~isfile(imagePath)
                    % optionally warn or skip silently
                    % warning('Image not found: %s', imagePath);
                    continue;
                end
                
                % Ensure all inputs to table are correct types:
                sSpecID = specID;            % string
                sConfig = config;            % string
                cConfigVec = {configVec};    % cell containing numeric row vector
                sImagePath = string(imagePath); % string
                nLoad = double(loadLevel);
                nCyclesSoFar = double(cyclesSoFar);
                nDamage = double(damageVal);
                
                % Append one-row table (types match newTbl variable types)
row = table( ...
    sSpecID, sConfig, cConfigVec, sImagePath, ...
    nLoad, nCyclesSoFar, lifeFraction, nDamage, ...
    'VariableNames', newTbl.Properties.VariableNames);

                newTbl = [newTbl; row];
            end
        end
        if ~isnan(cyclesLevel)
            cumPrev = cumPrev + cyclesLevel;
        end
    end
end
%% ---- ROI CROPPING PREVIEW (SANITY CHECK) ----
previewIdx = 700;
previewImgPath = newTbl.ImagePath(previewIdx);

rawImg = imread(previewImgPath);
if size(rawImg,3) == 3
    rawImg = rgb2gray(rawImg);
end

%croppedImg = imcrop(rawImg, ROI);

figure('Name','ROI Cropping Preview');
subplot(1,2,1);
imshow(rawImg, []);
title('Original Thermogram + ROI');


%% STEP 2: Split Data (use strings for spec lists)
trainSpecs = [
    "1row_Spec1","1row_Spec2","1row_Spec4","1row_Spec5", ...
    "2row_Spec1","2row_Spec3","2row_Spec4","2row_Spec5", ...
    "4row_Spec1","4row_Spec2","4row_Spec3","4row_Spec4"];

valSpecs = [ ...
    "1row_Spec3","2row_Spec2","4row_Spec5"];

trainMask = ismember(newTbl.SpecimenID, trainSpecs);
valMask   = ismember(newTbl.SpecimenID, valSpecs);

trainData = newTbl(trainMask, :);
valData   = newTbl(valMask, :);

%% STEP 2b: Training-only normalization stats
muLoad   = mean(trainData.LoadLevel, 'omitnan');
sigmaLoad = std(trainData.LoadLevel, 'omitnan'); if sigmaLoad==0, sigmaLoad=1; end
muCycles   = mean(trainData.CyclesSoFar, 'omitnan');
sigmaCycles = std(trainData.CyclesSoFar, 'omitnan'); if sigmaCycles==0, sigmaCycles=1; end
muDamage   = mean(trainData.Damage, 'omitnan');
sigmaDamage = std(trainData.Damage, 'omitnan'); if sigmaDamage==0, sigmaDamage=1; end

% Apply z-score normalization (all data using training stats)
newTbl.LoadLevel   = ((newTbl.LoadLevel - muLoad) ./ sigmaLoad) * w_load;
newTbl.CyclesSoFar = ((newTbl.CyclesSoFar - muCycles) ./ sigmaCycles) * w_cycles;
Damage_norm       = (newTbl.Damage - muDamage) ./ sigmaDamage;
newTbl.Damage     = Damage_norm * w_damage;

% Replace NaNs
newTbl.LoadLevel(isnan(newTbl.LoadLevel)) = 0;
newTbl.CyclesSoFar(isnan(newTbl.CyclesSoFar)) = 0;
newTbl.Damage(isnan(newTbl.Damage)) = 0;

% Update train/val after normalization
trainData = newTbl(trainMask, :);
valData   = newTbl(valMask, :);

%% STEP 3: Prepare Datastores
trainImgDS = imageDatastore(trainData.ImagePath, 'ReadFcn', @(x) preprocessImage(x, inputImageSize));
valImgDS   = imageDatastore(valData.ImagePath,   'ReadFcn', @(x) preprocessImage(x, inputImageSize));
configMatTrain = cell2mat(trainData.ConfigVec) * w_config;
configMatVal   = cell2mat(valData.ConfigVec)   * w_config;

trainTabDS = arrayDatastore([trainData.LoadLevel, trainData.CyclesSoFar, trainData.Damage, configMatTrain]);
valTabDS   = arrayDatastore([valData.LoadLevel,   valData.CyclesSoFar,   valData.Damage,   configMatVal]);

trainTargetDS = arrayDatastore(trainData.LifeFraction);
valTargetDS   = arrayDatastore(valData.LifeFraction);


trainDS = combine(trainImgDS, trainTabDS, trainTargetDS);
valDS   = combine(valImgDS, valTabDS, valTargetDS);

% ---- Apply metadata dropout during TRAINING only ----
trainDS = transform(trainDS, @(data) ...
    formatForNetwork(data, numConfigs, true, metaDropProb));

% ---- Validation uses FULL metadata (unchanged behavior) ----
valDS = transform(valDS, @(data) ...
    formatForNetwork(data, numConfigs, false, 0.0));


%% STEP 4: Define Network
backbone = eval([backboneName '()']);
lgraph = layerGraph(backbone);
lgraph = removeLayers(lgraph, removeLayerNames);

% Freeze (small fraction; original code used 0.02 — keep as-is)
numLayers = numel(lgraph.Layers);
freezeUpTo = round(numLayers * 0.6);
for idx = 1:freezeUpTo
    oldLayer = lgraph.Layers(idx);
    if isprop(oldLayer, 'WeightLearnRateFactor')
        newLayer = oldLayer;
        newLayer.WeightLearnRateFactor = 0;
        newLayer.BiasLearnRateFactor = 0;
        lgraph = replaceLayer(lgraph, oldLayer.Name, newLayer);
    end
end

% Image branch
imageLayers = [
    fullyConnectedLayer(512,'Name','fc_1')
    batchNormalizationLayer('Name','bn_1')
    reluLayer('Name','relu_1')
    %dropoutLayer(0.2,'Name','dropout_1')
    fullyConnectedLayer(256,'Name','fc_2')
    batchNormalizationLayer('Name','bn_2')
    reluLayer('Name','relu_2')
    %dropoutLayer(0.2,'Name','dropout_2')
    fullyConnectedLayer(128,'Name','fc_3')
    batchNormalizationLayer('Name','bn_3')
    reluLayer('Name','relu_3')
    dropoutLayer(0.2,'Name','dropout_3')
];
lgraph = addLayers(lgraph,imageLayers);
lgraph = connectLayers(lgraph, featureLayerName, 'fc_1');

% Tabular branch
tabularSize = 3 + numConfigs;
tabularInput = imageInputLayer([1 1 tabularSize],'Name','tabular_input','Normalization','none');
tabularLayers = [
    fullyConnectedLayer(512,'Name','fc_tab1')
    batchNormalizationLayer('Name','bn_tab1')
    reluLayer('Name','relu_tab1')
    %dropoutLayer(0.2,'Name','dropout_tab1')
    fullyConnectedLayer(256,'Name','fc_tab2')
    batchNormalizationLayer('Name','bn_tab2')
    reluLayer('Name','relu_tab2')
    %dropoutLayer(0.2,'Name','dropout_tab2')
    fullyConnectedLayer(128,'Name','fc_tab3')
    batchNormalizationLayer('Name','bn_tab3')
    reluLayer('Name','relu_tab3')
    %dropoutLayer(0.2,'Name','dropout_tab3')
    fullyConnectedLayer(64,'Name','fc_tab4')
    batchNormalizationLayer('Name','bn_tab4')
    reluLayer('Name','relu_tab4')
    dropoutLayer(0.2,'Name','dropout_tab4')
];
lgraph = addLayers(lgraph, tabularInput);
lgraph = addLayers(lgraph, tabularLayers);
lgraph = connectLayers(lgraph,'tabular_input','fc_tab1');

% Merge branches
mergedLayers = [
    concatenationLayer(3,2,'Name','concat')
    fullyConnectedLayer(128,'Name','fc_merged1')
    batchNormalizationLayer('Name','bn_merged1')
    reluLayer('Name','relu_merged1')
    % dropoutLayer(0.3,'Name','dropout_merged1')
    fullyConnectedLayer(64,'Name','fc_merged2')
    batchNormalizationLayer('Name','bn_merged2')
    reluLayer('Name','relu_merged2')
    dropoutLayer(0.2,'Name','dropout_merged2')
    fullyConnectedLayer(1,'Name','output')
    regressionLayer('Name','regression_output')
];
lgraph = addLayers(lgraph, mergedLayers);
lgraph = connectLayers(lgraph,'dropout_3','concat/in1');
lgraph = connectLayers(lgraph,'dropout_tab4','concat/in2');
fprintf('Metadata dropout probability during training: %.2f\n', metaDropProb);

%% STEP 5: Train
options = trainingOptions('adam', ...
    'MaxEpochs', 35, ...                 % SHORT, enough to see trend
    'MiniBatchSize', 32, ...             % Faster convergence
    'InitialLearnRate', 1e-3, ...        % Faster than 3e-4 for comparison
    'LearnRateSchedule', 'none', ...     % IMPORTANT: no LR decay
    'L2Regularization', 1e-5, ...
    'Shuffle','every-epoch', ...
    'ValidationData', valDS, ...
    'ValidationFrequency', 50, ...
    'ValidationPatience', 8, ...         % Early stop aggressively
    'Verbose', false, ...
    'Plots','training-progress');


[net, trainInfo] = trainNetwork(trainDS, lgraph, options);

%% STEP 6: Evaluate (ORIGINAL metadata-aware validation)
predictedVal = predict(net, valDS);

trueValFrac = valData.LifeFraction;
predValFrac = max(min(predictedVal,1),0);

mseVal = mean((predValFrac - trueValFrac).^2);

r2Val = 1 - sum((predValFrac - trueValFrac).^2) / ...
            sum((trueValFrac - mean(trueValFrac)).^2);


% Plot grouped by configuration (points only)
configsVal = string(valData.Configuration);
colors = lines(numel(configurations));

figure; hold on; grid on;
for c = 1:numel(configurations)
    mask = configsVal == string(configurations(c));
scatter(trueValFrac(mask), predValFrac(mask), ...
    60, 'filled', 'MarkerFaceColor', colors(c,:));

end

% Global ideal fit line (y=x)
plot([0 1], [0 1], 'r--','LineWidth',2);

xlabel('True Remaining Life Fraction');
ylabel('Predicted Remaining Life Fraction');

title(sprintf('Validation Set (metadata-aware): Overall MSE %.2f, R² %.2f', mseVal, r2Val));
legend([configurations, {'Ideal Fit'}],'Location','best');
hold off;

% Per-configuration metrics
for c = 1:numel(configurations)
    mask = configsVal == configurations(c);
    if any(mask)
        mse_c = mean((predValFrac(mask) - trueValFrac(mask)).^2);
        r2_c  = 1 - sum((predValFrac(mask) - trueValFrac(mask)).^2) / ...
                    sum((trueValFrac(mask) - mean(trueValFrac(mask))).^2);
    else
        mse_c = NaN; r2_c = NaN;
    end
    fprintf('%s (metadata-aware): MSE %.4f, R² %.4f\n', configurations(c), mse_c, r2_c);
end


% -------- Training Evaluation --------
predictedTrain = predict(net, trainDS);

trueTrainFrac = trainData.LifeFraction;
predTrainFrac = max(min(predictedTrain,1),0);

mseTrain = mean((predTrainFrac - trueTrainFrac).^2);

r2Train = 1 - sum((predTrainFrac - trueTrainFrac).^2) / ...
               sum((trueTrainFrac - mean(trueTrainFrac)).^2);


figure;
scatter(trueTrainFrac, predTrainFrac, 50,'g','filled');
xlabel('True Remaining Life Fraction');
ylabel('Predicted Remaining Life Fraction');

title(sprintf('Training Set: MSE %.2f, R² %.2f', mseTrain, r2Train));
grid on; hold on;
plot([0 1], [0 1], 'r--','LineWidth',2);

legend('Train Predictions','Ideal Fit','Location','best');
hold off;

% Optional: sample prediction display (keeps your earlier helper call)
% predictSample(net, valData, 5, inputImageSize, minRem, rangeRem, numConfigs);

%% === STRICT IMAGE-ONLY EVALUATION FOR FINAL SPECIMEN ===
% This block forces metadata to be zero for valData (final specimen),
% guaranteeing the network prediction is based only on the image.

% valData contains the final specimen(s) to be tested in image-only mode
testData = valData;

% --- Image-only datastore using the same preprocessImage function
testImgDS = imageDatastore(testData.ImagePath, ...
    'ReadFcn', @(x) preprocessImage(x, inputImageSize));

% --- STRICT: Zero-metadata dummy vector (same dimensionality used in training)
tabularSize = 3 + numConfigs;
numSamples  = height(testData);
dummyTabular = zeros(numSamples, tabularSize);   % FORCE metadata = 0
testTabDS = arrayDatastore(dummyTabular);

% --- Ground truth targets
testTargetDS = arrayDatastore(testData.LifeFraction);
testDS = combine(testImgDS, testTabDS, testTargetDS);
testDS = transform(testDS, @(data) ...
    formatForNetwork(data, numConfigs, false, 0.0));
predImageOnly = predict(net, testDS);

trueImgFrac = testData.LifeFraction;
predImgFrac = max(min(predImageOnly,1),0);

mseImageOnly = mean((predImgFrac - trueImgFrac).^2);

r2ImageOnly = 1 - sum((predImgFrac - trueImgFrac).^2) / ...
                 sum((trueImgFrac - mean(trueImgFrac)).^2);


fprintf('STRICT Image-only Validation (final specimen): MSE %.2f, R² %.2f\n', mseImageOnly, r2ImageOnly);


% Scatter plot: true vs predicted (image-only)
configsImg = string(testData.Configuration);
colors = lines(numel(configurations));

figure; hold on; grid on;

for c = 1:numel(configurations)
    mask = configsImg == string(configurations(c));
    if any(mask)
        scatter(trueImgFrac(mask), predImgFrac(mask), ...
            80, 'filled', 'MarkerFaceColor', colors(c,:));
    end
end

plot([0 1], [0 1], 'r--', 'LineWidth', 2);

xlabel('True Remaining Life Fraction');
ylabel('Predicted Remaining Life Fraction (Image-only)');
title(sprintf('STRICT Image-only Validation: MSE %.2f, R² %.2f', mseImageOnly, r2ImageOnly));
legend([configurations, {'Ideal Fit'}],'Location','best');

hold off;

%% === STEP 7: FEATURE VISUALIZATION ===
fprintf('\n=== Feature Visualization for %s backbone ===\n', backboneName);

% ---- Select representative layer per backbone ----
switch backboneName
    case 'vgg16'
        visualLayer = 'conv5_3';      % good spatial feature layer
        featureLayerName = 'fc7';     % already defined earlier
    case 'resnet18'
        visualLayer = 'res5b_relu';   % or 'res5b_branch2c'
        featureLayerName = 'pool5';
    case 'googlenet'
        visualLayer = 'inception_5b-output';
        featureLayerName = 'pool5-7x7_s1';
    otherwise
        warning('Backbone not explicitly handled; using last conv layer found.');
        convLayers = arrayfun(@(L)L.Name, lgraph.Layers(contains({lgraph.Layers.Name},'conv')), 'UniformOutput',false);
        visualLayer = convLayers{end};
end

% ---- Pick a sample image ----
sampleIdx = 50; % change to visualize another
if sampleIdx <= height(valData)
    sampleImgPath = valData.ImagePath(sampleIdx);
else
    sampleImgPath = valData.ImagePath(1);
end
img = preprocessImage(sampleImgPath, inputImageSize);

%% ---- 1. FEATURE MAP VISUALIZATION ----
fprintf('Generating feature maps from layer: %s\n', visualLayer);
% NOTE: activations on a subgraph requires the base network. If you get errors here,
% you can skip this block or adapt to your base network extraction method.
try
    % Attempt to get activations from the trained net
    act = activations(net, img, visualLayer, 'OutputAs', 'channels');
    numFilters = size(act,3);
    numToShow = min(36, numFilters);
    actShow = rescale(act(:,:,1:numToShow));
    figure('Name','CNN Feature Maps');
    montage(imresize(actShow, [64 64]));
    title(sprintf('Feature Maps (%s) — %s', visualLayer, backboneName), 'Interpreter','none');
catch ME
    warning('Feature map visualization skipped: %s', ME.message);
end

%% ---- GRAD-CAM VISUALIZATION (REGRESSION, ROI-AWARE) ----
fprintf('Generating Grad-CAM heatmap...\n');

try
    % Preprocessed image (already cropped)
    img = preprocessImage(sampleImgPath, inputImageSize);

    % Compute Grad-CAM using LAST CONV LAYER
    scoreMap = gradCAM(net, img, visualLayer);

    % Normalize CAM
    scoreMap = rescale(scoreMap);

    figure('Name','Grad-CAM (Cropped ROI)');
    imshow(img); hold on;
    imagesc(scoreMap, 'AlphaData', 0.45);
    colormap jet; colorbar;
    title(sprintf('Grad-CAM — Important Regions (%s)', backboneName), ...
          'Interpreter','none');
    hold off;

catch ME
    warning('Grad-CAM skipped: %s', ME.message);
end


%% ---- 3. FEATURE EMBEDDING (t-SNE) ----
fprintf('Extracting feature embeddings from layer: %s\n', featureLayerName);
try
    featureDS = imageDatastore(valData.ImagePath, 'ReadFcn', @(x) preprocessImage(x, inputImageSize));
    featuresVal = activations(net, featureDS, featureLayerName, 'OutputAs', 'rows');
    Y = tsne(featuresVal);
    configsVal = string(valData.Configuration);
    figure('Name','t-SNE of CNN Features');
    gscatter(Y(:,1), Y(:,2), configsVal);
    xlabel('t-SNE 1'); ylabel('t-SNE 2');
    title(sprintf('Feature Clustering by Configuration (%s)', backboneName), 'Interpreter','none');
    grid on;
catch ME
    warning('t-SNE feature embedding skipped: %s', ME.message);
end


%% --------- HELPER FUNCTIONS ---------
function imgOut = preprocessImage(imgPath, inputSize)

    % ---------------------- Handle missing files ----------------------
    if isempty(imgPath) || ~isfile(imgPath)
        imgOut = zeros([inputSize(1:2), 3], 'single');
        return;
    end

    % ------------------------- Read image ----------------------------
    img = imread(imgPath);

    % Ensure 3 channels
    if size(img,3) == 1
        img = repmat(img,[1 1 3]);
    elseif size(img,3) == 4
        img = img(:,:,1:3);
    end

    % Convert to floating point [0,1]
    img = im2single(img);

    % ------------------ Camera-invariant brightness -----------------
    % Convert to HSV
    hsvImg = rgb2hsv(img);

    % Normalize Value channel per image
    v = hsvImg(:,:,3);
    v = (v - mean(v(:))) / (std(v(:)) + 1e-8); % center & scale
    v = rescale(v);  % map back to [0,1]
    hsvImg(:,:,3) = v;

    % Convert back to RGB
    img = hsv2rgb(hsvImg);

    % ------------------ Mild smoothing to reduce camera noise --------
    img = imgaussfilt(img, 0.5);

    % ------------------ Resize to CNN input --------------------------
% ------------------ Resize to CNN input --------------------------
targetSize = inputSize(1:2);

scale = min(targetSize ./ size(img,[1 2]));
newSize = round(size(img,[1 2]) * scale);

img = imresize(img,newSize,'bilinear');   % <-- replace here

pad = targetSize - newSize;
img = padarray(img,floor(pad/2),0,'pre');
img = padarray(img,ceil(pad/2),0,'post');

    % ------------------ Clip for numerical stability -----------------
    img = max(min(img, 1), 0);

    imgOut = img;

end

function dataOut = formatForNetwork(dataIn, numConfigs, isTraining, metaDropProb)

    tabularSize = 3 + numConfigs;

    % Tabular input
    tab = single(reshape(dataIn{2}, [1 1 tabularSize]));

    % ---- METADATA DROPOUT (TRAINING ONLY) ----
    if isTraining
        if rand < metaDropProb
            tab(:) = 0;   % Drop metadata completely
        end
    end

    dataOut = {
        dataIn{1}, ...    % Image
        tab, ...          % Tabular (possibly dropped)
        single(dataIn{3}) % Target
    };
end
