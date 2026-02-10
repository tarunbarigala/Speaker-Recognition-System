function [Rabbit_Energy, Rabbit_Location, CNVG,X,input_weightsu,hidden_weightsu1,hidden_weightsu2,bi1,bi2,bi3] = optimizeWithHHOproject_timit_final(Function_name, N, T,X,train_inputs, train_labels, input_nodes, hidden_nodes1,hidden_nodes2, output_nodes)
    % Load details of the selected benchmark function
    [lb, ub, dim, fobj] = Get_Functions_detailsproject_timit_final(Function_name,N,X,train_inputs, train_labels, input_nodes, hidden_nodes1,hidden_nodes2, output_nodes);
    
    % Run HHO algorithm
    [Rabbit_Energy, Rabbit_Location, CNVG,X,input_weightsu,hidden_weightsu1,hidden_weightsu2,bi1,bi2,bi3] = HHOproject_timit_final(N, T, lb, ub, dim, fobj,X);
   
end
