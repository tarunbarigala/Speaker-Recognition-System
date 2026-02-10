function [lb, ub, dim, fobj] = Get_Functions_detailsproject_timit_final(F,N,X, train_inputs, train_labels, input_nodes, hidden_nodes1,hidden_nodes2, output_nodes)

switch F
    case 'F1'
        fobj = @F1;
        lb=-5;
        ub=5;
        dim=N;
end

function o = F1(x)
    a = input_nodes * hidden_nodes1;
    input_weights = reshape(X(1:a), input_nodes,hidden_nodes1);
    b = hidden_nodes1 * hidden_nodes2;
    c = a + b;
    hidden_weights1 = reshape(X(a + 1:c), hidden_nodes1,hidden_nodes2);
    d=hidden_nodes2*output_nodes;
    e=c+d;
    hidden_weights2=reshape(X(c+1:e),hidden_nodes2,output_nodes);
  
    f=e+hidden_nodes1;
    g=f+hidden_nodes2;
    h=g+output_nodes;
    b1=reshape(X(e+1:f), hidden_nodes1, 1)';
    b2=reshape(X(f+1:g), hidden_nodes2, 1)';
    b3=reshape(X(g+1:h), output_nodes, 1)';
    input_weights = input_weights.* sqrt(2 / input_nodes); % Initialize weights with proper scaling
    hidden_weights1=hidden_weights1.* sqrt(2 / hidden_nodes1);
    hidden_weights2=hidden_weights2.* sqrt(2 / hidden_nodes2);
    b1=b1.*sqrt(2/input_nodes);
    b2=b2.*sqrt(2/hidden_nodes1);
    b3=b3.*sqrt(2/hidden_nodes2);
    % FORWARD PASS
    for k = 1:length(train_inputs)
       
        z1= train_inputs(k,:);
   
        v1 = (z1*input_weights)+b1;
        y1 = logsig(v1);
        v2 = (y1*hidden_weights1)+b2;
        y2 = logsig(v2);
        v3 = (y2 * hidden_weights2)+b3;
        y3 = logsig(v3);

        % ERROR CALCULATION
        
        e = train_labels(k,:)-y3;
    end
    
    % Error after each epoch
    E= sum(e.^2)/output_nodes;
    o=E;
end
end

