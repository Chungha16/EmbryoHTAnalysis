%% Quantitative Analysis for data acquired at t = 24 h

% set directory
% data_dir = ''; %file_directory
% em_name = 'Exp1__em0008__time24h.h5'; %file_name

% meta info of the data
n_m = 1.3360; % medium RI
res_x = 0.175938293337822; % pixel size [um]
res_y = 0.175938293337822; % [um]
res_z = 1.093114018440247; % [um]

% Extract params 
params = [];
em_idx = 1;

%load data
cd(data_dir)
ri = h5read(em_name, '/HT_data'); % HT data
    em_mask =  h5read(em_name, '/embryo_mask'); % 3D cell mask  
    cl_mask = h5read(em_name, '/cell_mask'); % 3D cell mask  
    cy_mask = h5read(em_name, '/cytoplasm_mask'); % 3D cytoplasm mask
mask_ri = ri.*single(em_mask);

% Embryo-level Parameters 
    % data name
    params(em_idx).EmbryoName = em_name;

    % cell number
    params(em_idx).CellNumber = max(cl_mask(:)); % cell number
    
    % center of mass of embryo
    numSlices = size(em_mask, 3);
    maskArea = zeros(numSlices, 1); 
        for z = 1:numSlices
            maskArea(z) = sum(em_mask(:, :, z), 'all'); 
        end        
        % find the slice of maxium area 
        [~, maxSlice] = max(maskArea);
    emCoM = CenterOfMass(mask_ri(:,:,maxSlice)); emCoM(3) = maxSlice;
    params(em_idx).emCoM = emCoM; % cell number


for bl_idx = 1: params(em_idx).CellNumber  
    %%%%%%%%%%%%%%%%%%%%%%%%%%%
    %%%%%%%%%% Cell %%%%%%%%%%%
    %%%%%%%%%%%%%%%%%%%%%%%%%%%
    cell_mask = (cl_mask == bl_idx);
    
    % center of mass 
    cell_img = cell_mask.*ri;        
    cellCoM = CenterOfMass (cell_img); % center of mass    

    params(em_idx).cells(bl_idx).CoM = cellCoM; 

    % area [pixel]
    params(em_idx).cells(bl_idx).Area = sum(cell_mask(:));

    % RI
    ri_1d_vector = cell_img(cell_img ~=0);
    ri_mean = mean(ri_1d_vector);
    ri_std = std(ri_1d_vector);
      
    params(em_idx).cells(bl_idx).RImean = ri_mean; % mean RI 
    params(em_idx).cells(bl_idx).RICV = ri_std/ri_mean; % RI heterogeneity

    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    %%%%%%%%%% Cytoplasm %%%%%%%%%%%
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    cyto_mask = (cy_mask == bl_idx);
   
    cytoCenter = CenterOfMass (cyto_mask); % center of mask
    % cellCoM = CenterOfMass (cell_img); % center of mass               
    
    % Crop FoV for efficient data processing
    [rows, cols] = find(max(cyto_mask,[],3)); % 2D in-focus slice
    padding = 50; 
    crop_pos = [min(rows)-padding, max(rows)+padding, min(cols)-padding, max(cols)+padding];
    
    cropped_mask = cyto_mask(crop_pos(1):crop_pos(2), crop_pos(3):crop_pos(4), cytoCenter(3));
    cropped_ri = ri(crop_pos(1):crop_pos(2), crop_pos(3):crop_pos(4), cytoCenter(3));             

    % RI
    cropped_cyto = single(cropped_mask).*cropped_ri;
    ri_1d_vector = cropped_cyto(cropped_cyto ~=0);
    ri_mean = mean(ri_1d_vector);
    ri_std = std(ri_1d_vector);        
   
    params(em_idx).cells(bl_idx).RImean_cy = ri_mean;
    params(em_idx).cells(bl_idx).RIstd_cy = ri_std;
    params(em_idx).cells(bl_idx).RICV_cy = ri_std/ri_mean;

    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    %%%%% Cytoplasmic Refractile Foci (RF) %%%%%
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    %% Rule-Based Segmentation of cytoplasmic granules

    % Overall: Gradient RI of Cropped FOV
    gradRI = imgradient(cropped_ri); % gradImg(gradImg>10000)=0;
    gradRI = imgaussfilt(imgaussfilt(gradRI, [1.5 1.5])); 

    % Generate Initial Mask for RFs in Cropped FOV          
    all_gradRI = gradRI.*cropped_mask; % 
    RF_mask = imbinarize(all_gradRI, 0.35.*max(all_gradRI(:))); %  adjustable threshold

    RF_gradRI = RF_mask.*gradRI;
   
    % Divide the Mask into 2 Regions: Core/Boundary of RFs
    erodedI = imerode(cropped_cyto, offsetstrel('ball',8,8)); % find core 
    
    core_mask = erodedI>0;  
    boundary_mask = cropped_mask-core_mask; %boundary
    
    % core_granule = granule_gradRI.*core_mask;
    core_RF_mask = RF_mask.*core_mask;
        boundary_RF_mask = imbinarize(RF_gradRI.*boundary_mask, 0.5.*max(all_gradRI(:))); %edge
        boundary_RF_mask = imopen(double(boundary_RF_mask), strel('ball',3,3));
        boundary_RF_mask = imclose(double(boundary_RF_mask), strel('ball',3,3));
        boundary_RF_mask = imdilate(boundary_RF_mask, offsetstrel('ball',3,3));
        boundary_RF_mask = boundary_RF_mask>min(boundary_RF_mask(:));
    boundary_RF_mask = boundary_RF_mask.*cropped_mask;
    % figure; imagesc(edge_mask_high)        
   
    ri_threshold_mask = cropped_ri > 13400;
    
    % Generate Final Mask for RFs in Cropped FOV    
    RF_mask = (core_RF_mask | boundary_RF_mask).*ri_threshold_mask;

    % Fine Tuning of the Mask
    RF_mask = imfill(RF_mask, "holes"); 
    RF_mask = imopen(RF_mask.*cropped_ri, strel('disk',1))>0;

    % size thresholding 
    [labeledImage, numRFs] = bwlabel(RF_mask,4);
    SmallAreaThreshold = (0.5)^2/(res_x^2); % remove objects of its size < 0.5 um^2 
    RFMeasurements = regionprops(labeledImage, 'Area');
    SmallAreaMask = ismember(labeledImage, find([RFMeasurements.Area] < SmallAreaThreshold));
    RF_mask(SmallAreaMask) = 0; 
   
    %%
    % label RFs
    [labeledImage, numRFs] = bwlabel(RF_mask,4);

    % measure
    RFMeasurements = regionprops(labeledImage, 'Area', 'Centroid');
    RImeasurements = regionprops(labeledImage, cropped_ri, 'PixelValues');
    pixelValuesCellArray = {RImeasurements.PixelValues};        

    % extract params
    RF_Area = [RFMeasurements.Area]; % area [pixel]

    RF_RIMean = cellfun(@mean, pixelValuesCellArray); % mean RI

    
    % Density (# of granules per cytoplasmic area)
    NumDensity = numRFs / sum(cropped_mask(:));      

    % Nearest neighbor analysis  
        grCentroids = cat(1, RFMeasurements.Centroid);
        distances = pdist(grCentroids, 'euclidean'); % Calculate pairwise distances; nC2

        % Convert to square form and set diagonal to Inf for proper min calculation
        squareDistances = squareform(distances);
        squareDistances(1:numRFs+1:end) = Inf;

        % Find minimum distance for each granule (nearest neighbor)
    nearestNeighborDistance = min(squareDistances, [], 2);
    
    params(em_idx).cells(bl_idx).RFNum =  numRFs;%zeros(length(mk_tsctruct), 2); %column 1 = cell #; column 2 = mask area; column 3 = Center of Mass
    params(em_idx).cells(bl_idx).RFArea = RF_Area;
    params(em_idx).cells(bl_idx).RFNumDensity =  NumDensity;
    params(em_idx).cells(bl_idx).RFRImean = RF_RIMean;
    params(em_idx).cells(bl_idx).RFNearestDist =  nearestNeighborDistance';   
end

params; 

%%%%%%%%%%%%%%%%%%%%%%
%%%% Feature List %%%%
%%%%%%%%%%%%%%%%%%%%%%
cell = [params.cells];

%% cell number 
cell_num = [params.CellNumber]'; 

fprintf(['Cell Number: ' num2str(cell_num) '\n'])
%% cell area 
cell_area_sg = [cell.Area]'.*res_x^2; % cell area (single-cell level)

% embryo-level
em_idx = [0 cumsum(cell_num')]+1;
cell_area = zeros(size(cell_num',2),2);
for i = 1: length(cell_num)
    temp = cell_area_sg(em_idx(i):em_idx(i+1)-1);
    cell_area(i,1) = mean(temp); % mean cell area [um^2]
    cell_area(i,2) = std(temp)./cell_area(i,1); % cell are asymmetry
end

fprintf(['mean cell area: ' num2str(cell_area(1,1)) ' um^2\n'])
fprintf(['cell area asymmetry: ' num2str(cell_area(1,2)) '\n'])

%% cell 3D spatial arrangement

% get pos
cellCoM = vertcat(cell.CoM); 
emCoM = vertcat(params.emCoM);

% embryo-level
em_idx = [0 cumsum(cell_num')]+1;
cell_dist = zeros(size(cell_num',2),2);

for i = 1: length(cell_num) % # of bl inside a single embryo
    temp = cellCoM(em_idx(i):em_idx(i+1)-1,:);
    blDist = 1: size(temp,1);
    for ii = 1: size(temp,1) % each bl
        % blDist(ii) = sqrt( (cellCoM(ii,1)-emCoM(i,1))^2+(cellCoM(ii,2)-emCoM(i,2))^2+(cellCoM(ii,3)-emCoM(i,3))^2 ).*res_x ;  
        blDist(ii) = sqrt( (temp(ii,1)-emCoM(i,1))^2+(temp(ii,2)-emCoM(i,2))^2+(temp(ii,3)-emCoM(i,3))^2 ).*res_x ;          
    end
    cell_dist(i,1) = mean(blDist); % mean cell displacement [um]
    cell_dist(i,2) = std(blDist)./cell_dist(i,1); % cell spatial variability
end

fprintf(['mean cell displacement: ' num2str(cell_dist(1,1)) ' um\n'])
fprintf(['cell spatial variability: ' num2str(cell_dist(1,2)) '\n'])
%% cell intercellular contact point (ICCP)

% preprocess 
    em_idx = [0 cumsum(cell_num')]+1;
    blDist = [];
        for i = 1: length(cell_num') % # of nucleus inside a single embryo
            temp = cellCoM(em_idx(i):em_idx(i+1)-1,:);
            for ii = 1: size(temp,1) % each nucleus 
                pos = [(cellCoM(ii,1)-emCoM(i,1)) (cellCoM(ii,2)-emCoM(i,2)) (cellCoM(ii,3)-emCoM(i,3))] .*res_x;% / emRadi_a(i);
                blDist = [blDist; pos];
            end
        end
    
    blRadi = sqrt(cell_area_sg/pi);


ICCP = [];

for i = 1: length(cell_num) % # of cells inside a single embryo
    blDist = blDist(em_idx(i):em_idx(i+1)-1,:); % cell position
    blRadi = blRadi(em_idx(i):em_idx(i+1)-1,:); % cell radius

        % Calculate pairwise squared differences using bsxfun
        diffX = bsxfun(@minus, blDist(:,1), blDist(:,1)');
        diffY = bsxfun(@minus, blDist(:,2), blDist(:,2)');
        diffZ = bsxfun(@minus, blDist(:,3), blDist(:,3)');

        squaredDiffs = diffX.^2 + diffY.^2 + diffZ.^2;

        % Take the square root to get the Euclidean distance: d_ij
        pairwiseDistMatrix = sqrt(squaredDiffs);
   
        % Calculate pairwise summation using bsxfun: r_i + r_j
        pairwiseSumMatrix = bsxfun(@plus, blRadi, blRadi');
        pairwiseSumMatrix(1:size(pairwiseSumMatrix, 1) + 1:end) = 0;
  
        pairwiseKissingNum = pairwiseDistMatrix < pairwiseSumMatrix;
        KissingNum = sum(pairwiseKissingNum(:))/2; 
        ICCP = [ICCP KissingNum];
    % end
end

ICCP; 
fprintf(['ICCP: ' num2str(ICCP) ' \n'])

%% cell dry mass density & RI heterogeneity 

RICV = [cell.RICV]'; 
RImean = [cell.RImean]';

% convert RI to dry mass density 
cell_DrymassDensity = (mean(RImean)-n_m*10000)*1000/0.18/10000; % [mg/ml]
cell_RI_heterogeneity = mean(RICV);

fprintf(['cell mean dry mass density: ' num2str(cell_DrymassDensity) ' [mg/ml]\n'])
fprintf(['cell RI heterogeneity: ' num2str(cell_RI_heterogeneity) ' [mg/ml]\n'])
%% cytoplasm dry mass density & RI heterogeneity

cyRImean = [cell.RImean_cy]'; 
cyRICV = [cell.RICV_cy]'; 

% convert RI to dry mass density 
cyto_DrymassDensity = (mean(cyRImean)-n_m*10000)*1000/0.18/10000; % [mg/ml]
cyto_RI_heterogeneity = mean(cyRICV);

fprintf(['cytoplasm mean dry mass density: ' num2str(cyto_DrymassDensity) ' [mg/ml]\n'])
fprintf(['cytoplasm RI heterogeneity: ' num2str(cyto_RI_heterogeneity) ' \n'])
%% cytoplasmic RFs features

% dry mass density [mg/ml]
RFRImean = [(cell.RFRImean)]';
RF_DrymassDensity = (mean(RFRImean)-n_m*10000)*1000/0.18/10000; % [mg/ml]

fprintf(['dry mass density of RFs: ' num2str(RF_DrymassDensity) ' [mg/ml]\n'])

% mean area [um^2]
RFArea = [cell.RFArea]'*res_x^2; 
fprintf(['mean area of RFs: ' num2str(mean(RFArea)) ' um^2\n'])

% number density per cytoplasm [-um^2]
RFNumDensity = [cell.RFNumDensity]'/(res_x^2)'; 
fprintf(['RFs per cytoplasm: ' num2str(mean(RFNumDensity)) ' um^-2\n'])

% nearest distance between RFs [um]
RFNearestDist = [cell.RFNearestDist]'*res_x;
fprintf(['Nearest distance between RFs: ' num2str(mean(RFNearestDist)) ' um\n'])

